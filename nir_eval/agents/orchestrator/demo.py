"""Explicit scripted fixture, never a substitute for a production LLM."""
import json
from .transport import ToolResponse

class ValidationRouter:
    model='validation-script-not-a-language-model'
    is_fixture=True
    def choose(self,messages,tools):
        state=json.loads(messages[-1]['content'])
        if not state['selector_ready']:name,args='validate_and_forward',{'target':'selector','payload':state['card_ref']}
        elif state['search_result'] is None:name,args='search_knowledge',{'card_ref':state['card_ref']}
        elif not state['runner_complete']:name,args='validate_and_forward',{'target':'runner','payload':state['card_ref']}
        elif state['selection_status'] is None:name,args='run_selection',{'run_ref':state['run_ref']}
        else:name,args='finish',{'summary':'Validation demo only; no model measurements.'}
        return ToolResponse(tool_calls=[{'id':'validation-'+str(state['step']),'name':name,'arguments':args,'invalid_arguments':False}])
