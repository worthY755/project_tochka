"""Lazy, bounded MCP stdio transport using JSON-RPC 2.0 newline framing."""
import os
import queue
import re
import subprocess
import threading
import time
from collections import deque

from ... import __version__
from ...business.schema import ValidationError,fields,string,strict_json,canonical,digest
from .mcp_schema import validate,check_schema

PROTOCOL='2025-06-18'
MAX_MESSAGE=1024*1024


class MCPError(RuntimeError):
    def __init__(self,code,*,details=None,attempted=False):
        super().__init__(code);self.code=code;self.details=details;self.request_attempted=attempted


def validate_servers(servers):
    if not isinstance(servers,list) or len(servers)>10:raise ValidationError('Expected at most 10 MCP servers')
    names=set()
    for server in servers:
        fields(server,('name','command','args','env_names'))
        if not isinstance(server['name'],str) or not re.fullmatch('[A-Za-z0-9_.-]{1,80}',server['name']):raise ValidationError('Invalid MCP server name')
        if server['name'] in names:raise ValidationError('Duplicate MCP server name')
        names.add(server['name']);string(server['command'],2048)
        if not isinstance(server['args'],list) or len(server['args'])>100:raise ValidationError('Invalid MCP argument list')
        for arg in server['args']:string(arg,10000,nonempty=False)
        env=server['env_names']
        if not isinstance(env,list) or len(env)>100 or any(not isinstance(name,str) or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,119}',name) for name in env) or len(set(env))!=len(env):
            raise ValidationError('Invalid MCP environment name whitelist')
    return servers


class StdioServer:
    def __init__(self,config,timeout=10):
        self.config=config;self.timeout=timeout;self.process=None;self.messages=queue.Queue(maxsize=64)
        self.readers=[];self.writers=[];self.stderr=deque(maxlen=16);self.counter=0;self.protocol=None;self.tools=None
        self.rpc_calls=0

    def _offer(self,value):
        try:self.messages.put_nowait(value)
        except queue.Full:pass  # A full queue is treated as a bounded protocol failure by the caller.

    def _read(self):
        try:
            while True:
                line=self.process.stdout.readline(MAX_MESSAGE+1)
                if not line:self._offer(MCPError('mcp_server_exited'));return
                if len(line)>MAX_MESSAGE or not line.endswith(b'\n'):self._offer(MCPError('mcp_response_limit'));return
                self._offer(line)
        except (OSError,ValueError):self._offer(MCPError('mcp_read_failed'))

    def _errors(self):
        try:
            while True:
                part=self.process.stderr.read(1024)
                if not part:return
                self.stderr.append(part)
        except (OSError,ValueError):return

    def start(self):
        if self.process is not None and self.process.poll() is None:return
        if self.process is not None:self.close()
        self.messages=queue.Queue(maxsize=64);self.readers=[];self.writers=[];self.stderr=deque(maxlen=16);self.protocol=None
        technical=('PATH','SystemRoot','WINDIR','TEMP','TMP','TMPDIR','LANG','LC_ALL')
        env={name:os.environ[name] for name in [*technical,*self.config['env_names']] if name in os.environ}
        env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
        try:
            self.process=subprocess.Popen([self.config['command'],*self.config['args']],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,env=env,bufsize=0,shell=False)
        except OSError:raise MCPError('mcp_start_failed') from None
        self.readers=[threading.Thread(target=self._read,daemon=True),threading.Thread(target=self._errors,daemon=True)]
        for thread in self.readers:thread.start()
        try:
            result=self.request('initialize',{'protocolVersion':PROTOCOL,'capabilities':{},'clientInfo':{'name':'tochka','version':__version__}})
            if not isinstance(result,dict) or result.get('protocolVersion')!=PROTOCOL or not isinstance(result.get('capabilities'),dict) or 'tools' not in result['capabilities']:
                raise MCPError('mcp_incompatible_initialize')
            self.protocol=result['protocolVersion'];self.send({'jsonrpc':'2.0','method':'notifications/initialized'})
            self.tools=None
        except BaseException:self.close();raise

    def send(self,message,deadline=None):
        body=(canonical(message)+'\n').encode('utf-8')
        if len(body)>MAX_MESSAGE:raise MCPError('mcp_request_limit')
        done=queue.Queue(maxsize=1)
        def write():
            try:
                remaining=memoryview(body)
                while remaining:
                    written=self.process.stdin.write(remaining)
                    if not written:raise OSError('Closed MCP pipe')
                    remaining=remaining[written:]
                self.process.stdin.flush();done.put(None)
            except (OSError,ValueError):done.put(MCPError('mcp_write_failed'))
        thread=threading.Thread(target=write,daemon=True);self.writers.append(thread);thread.start()
        left=max(0,(deadline or time.monotonic()+self.timeout)-time.monotonic())
        try:result=done.get(timeout=left)
        except queue.Empty:raise MCPError('mcp_timeout',attempted=True) from None
        if result:raise result

    def request(self,method,params):
        self.counter+=1;self.rpc_calls+=1;identifier=self.counter;deadline=time.monotonic()+self.timeout
        try:
            self.send({'jsonrpc':'2.0','id':identifier,'method':method,'params':params},deadline)
            for _ in range(64):
                try:raw=self.messages.get(timeout=max(0,deadline-time.monotonic()))
                except queue.Empty:raise MCPError('mcp_timeout',attempted=True) from None
                if isinstance(raw,MCPError):raise raw
                try:message=strict_json(raw.decode('utf-8'))
                except (ValueError,UnicodeError):raise MCPError('mcp_invalid_json') from None
                if not isinstance(message,dict) or message.get('jsonrpc')!='2.0':raise MCPError('mcp_invalid_envelope')
                if 'method' in message:
                    if message['method']=='notifications/tools/list_changed':self.tools=None
                    if 'id' in message:
                        if message['method']=='ping':reply={'jsonrpc':'2.0','id':message['id'],'result':{}}
                        else:reply={'jsonrpc':'2.0','id':message['id'],'error':{'code':-32601,'message':'Client capability not supported'}}
                        self.send(reply,deadline)
                    continue
                if type(message.get('id')) is not int or message['id']!=identifier:raise MCPError('mcp_unexpected_response')
                if 'error' in message:raise MCPError('mcp_rpc_error',details=message['error'],attempted=True)
                if 'result' not in message or not isinstance(message['result'],dict):raise MCPError('mcp_invalid_result')
                return message['result']
            raise MCPError('mcp_notification_limit')
        except MCPError:
            self.close();raise

    def catalog(self):
        self.start()
        if self.tools is not None:return self.tools
        tools={};cursor=None;seen=set()
        for _ in range(10):
            result=self.request('tools/list',{'cursor':cursor} if cursor else {})
            if not isinstance(result.get('tools'),list):raise MCPError('mcp_invalid_catalog')
            for tool in result['tools']:
                if not isinstance(tool,dict) or not isinstance(tool.get('name'),str) or not isinstance(tool.get('inputSchema'),dict):raise MCPError('mcp_invalid_catalog')
                string(tool['name'],200)
                if tool['name'] in tools or len(tools)>=100:raise MCPError('mcp_invalid_catalog')
                tools[tool['name']]=tool
            cursor=result.get('nextCursor')
            if cursor is None:self.tools=tools;return tools
            if not isinstance(cursor,str) or not cursor or len(cursor)>2000 or cursor in seen:raise MCPError('mcp_invalid_cursor')
            seen.add(cursor)
        raise MCPError('mcp_catalog_limit')

    def close(self):
        process=self.process
        if process is None:return
        if process.poll() is None:
            if not any(t.is_alive() for t in self.writers):
                try:process.stdin.close()
                except (OSError,ValueError):pass
                try:process.wait(timeout=.5)
                except subprocess.TimeoutExpired:pass
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=2)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=2)
        for stream in [process.stdin,process.stdout,process.stderr]:
            try:stream.close()
            except (OSError,ValueError):pass
        for thread in [*self.readers,*self.writers]:thread.join(timeout=1)
        self.tools=None


class MCPManager:
    def __init__(self,servers,*,max_calls=6,timeout_seconds=10):
        validate_servers(servers)
        if type(max_calls) is not int or not 0<=max_calls<=1000:raise ValidationError('Invalid MCP call budget')
        if type(timeout_seconds) not in (int,float) or not 0<timeout_seconds<=180:raise ValidationError('Invalid MCP timeout')
        self.servers={s['name']:s for s in servers};self.clients={};self.max_calls=max_calls;self.timeout=timeout_seconds
        self.calls=0;self.lock=threading.RLock();self.closed=False
        self.secrets=[os.environ[name] for s in servers for name in s['env_names'] if os.environ.get(name)]

    def redact(self,value):
        self.secrets=list(set([*self.secrets,*[os.environ[name] for s in self.servers.values() for name in s['env_names'] if os.environ.get(name)]]))
        secrets=sorted(self.secrets,key=len,reverse=True)
        def clean(value):
            if isinstance(value,str):
                for secret in secrets:value=value.replace(secret,'[REDACTED_MCP_ENV]')
                return value
            if isinstance(value,list):return [clean(x) for x in value]
            if isinstance(value,dict):return {clean(k):clean(v) for k,v in value.items()}
            return value
        return clean(value)

    def call(self,server,tool,arguments):
        string(server,80)
        if self.closed:raise MCPError('mcp_manager_closed')
        self.redact(None)  # Remember env values at lazy startup, including rotated credentials.
        if server not in self.servers:raise ValidationError('MCP server is not whitelisted')
        if tool is not None:string(tool,200)
        if not isinstance(arguments,dict):raise ValidationError('MCP arguments must be an object')
        with self.lock:
            if tool is not None and self.calls>=self.max_calls:raise MCPError('mcp_budget_exhausted')
            client=self.clients.setdefault(server,StdioServer(self.servers[server],self.timeout))
            try:
                tools=client.catalog()
                if tool is None:
                    if arguments:raise ValidationError('Discovery takes empty arguments')
                    return {'kind':'catalog','server':server,'tools':self.redact(list(tools.values())),'mcp_calls':self.calls,'protocol_version':client.protocol}
                if tool not in tools:raise MCPError('mcp_unknown_tool',details={'available_tools':list(tools)})
                validate(arguments,tools[tool]['inputSchema'])
                self.calls+=1
                result=client.request('tools/call',{'name':tool,'arguments':arguments})
                if 'isError' in result and type(result['isError']) is not bool:raise MCPError('mcp_invalid_result',attempted=True)
                if result.get('isError'):raise MCPError('mcp_tool_error',details=self.redact(result),attempted=True)
                return {'kind':'tool_result','server':server,'tool':tool,'result':self.redact(result),'mcp_calls':self.calls,'protocol_version':client.protocol}
            except MCPError as exc:
                exc.details=self.redact(exc.details);raise

    def summary(self):
        return {'mcp_calls':self.calls,'max_mcp_calls':self.max_calls,'servers':{
            name:{'protocol_version':client.protocol,'rpc_calls':client.rpc_calls,'closed':client.process is None or client.process.poll() is not None}
            for name,client in self.clients.items()}}

    def close(self):
        with self.lock:
            for client in self.clients.values():client.close()
            self.closed=True
