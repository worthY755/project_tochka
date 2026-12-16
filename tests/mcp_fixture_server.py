"""Owned JSON-RPC fixture. No sockets, files, shell commands or external APIs."""
import json
import os
import sys
import time

mode=sys.argv[1] if len(sys.argv)>1 else 'normal'

def send(message):
    sys.stdout.buffer.write((json.dumps(message,ensure_ascii=False)+'\n').encode('utf-8'));sys.stdout.buffer.flush()

for raw in sys.stdin.buffer:
    request=json.loads(raw.decode('utf-8'));method=request['method'];identifier=request.get('id')
    if identifier is None:continue
    if mode=='hang':time.sleep(20)
    if mode=='bad-json':sys.stdout.buffer.write(b'not-json\n');sys.stdout.buffer.flush();continue
    if method=='initialize':
        result={'protocolVersion':'unsupported' if mode=='bad-version' else '2025-06-18','capabilities':{'tools':{}},'serverInfo':{'name':'owned-fixture','version':'1'}}
    elif method=='tools/list':
        result={'tools':[
            {'name':'add','inputSchema':{'type':'object','properties':{'a':{'type':'number'},'b':{'type':'number'}},'required':['a','b'],'additionalProperties':False}},
            {'name':'secret','inputSchema':{'type':'object','additionalProperties':False}},
            {'name':'wait','inputSchema':{'type':'object','additionalProperties':False}},
            {'name':'unsafe_schema','inputSchema':{'type':'object','properties':{'x':{'type':'string','pattern':'.*'}}}},
            {'name':'failure','inputSchema':{'type':'object','additionalProperties':False}}]}
    elif method=='tools/call':
        tool=request['params']['name'];args=request['params']['arguments']
        if tool=='wait':time.sleep(20)
        if tool=='add':value=args['a']+args['b']
        elif tool=='secret':value=os.environ.get('TOCHKA_MCP_FIXTURE_SECRET','absent')
        else:value='fixture error'
        result={'content':[{'type':'text','text':str(value)}],'structuredContent':{'value':value},'isError':tool=='failure'}
    else:
        send({'jsonrpc':'2.0','id':identifier,'error':{'code':-32601,'message':'Unsupported method'}});continue
    send({'jsonrpc':'2.0','id':identifier,'result':result})
