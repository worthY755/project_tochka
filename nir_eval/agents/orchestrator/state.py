from typing import TypedDict

class AgentState(TypedDict,total=False):
    messages:list[dict]
    card_ref:dict
    step:int
    llm_calls:int
    api_requests_attempted:int
    request_attempts_unknown:int
    selector_ready:bool
    search_result:dict | None
    runner_called:bool
    runner_complete:bool
    run_ref:dict | None
    run_record:dict | None
    selection:dict | None
    knowledge_recorded:bool
    finished:bool
    invalid_streak:int
    previous_call:str | None
    identical_calls:int
    recover_counts:dict
    failure:dict | None
    pending_call:dict | None
    fallback:bool
    outcome:dict
    status:str

    reply_usage:dict
    reply_metadata:dict
    reply_latency:float | None
    reply_prompt_sha256:str | None

    mcp_calls:int
    mcp_failures:int
    mcp_recover_required:bool
