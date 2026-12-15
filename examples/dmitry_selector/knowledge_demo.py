"""Synthetic knowledge demo: no models, no networks, no claims about real quality."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from examples.dmitry_selector.make_fixture import make_fixture,POLICY
from nir_eval.agents.common import read,write,copy_json
from nir_eval.business.schema import digest,load_jsonl
from nir_eval.process_analyst.schema import validate_card,solver_case
from nir_eval.model_selector.knowledge import KnowledgeBase,make_entry


def export_card(root,experiment,*,query=False,unrelated=False):
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    case=load_jsonl(Path(experiment)/'inputs/cases.jsonl')[0]
    rubric=load_jsonl(Path(experiment)/'inputs/rubrics.jsonl')[0]
    if query:case['task']='Пожалуйста, напишите вежливую просьбу сообщить дату доставки.'
    if unrelated:
        case.update(task='Calculate orbital resonance for pulsars.',context='Astrophysics galaxy angular momentum.')
        rubric['criteria']=[{'id':'orbital','description':'Orbital resonance derivation.','weight':1}]
    card=validate_card({'schema_version':'process-analyst-v1','process':{'name':'Доставка — синтетическое демо','goal':'Проверить интеграцию на фикстурах'},
        'case':case,'rubric':rubric,'policy':copy_json(POLICY),'documents':[]})
    confirmation={'card_sha256':digest(card),'confirmed_at_utc':'2026-12-15T00:00:00+00:00','provenance':'synthetic-demo-confirmation','calls':[]}
    for name,value in [('task_card.json',card),('cases.jsonl',solver_case(card)),('rubrics.jsonl',rubric),('policy.json',card['policy']),('confirmation.json',confirmation)]:write(root/name,value)
    return root


def demo(output):
    root=Path(output).resolve();root.mkdir(parents=True,exist_ok=False)
    first=make_fixture(root/'first');second=make_fixture(root/'second',mode='unknown')
    card=export_card(root/'confirmed',first)
    kb=KnowledgeBase(root/'knowledge',threshold=.8,allow_synthetic=True)
    kb.record(make_entry(card,first,allow_synthetic=True));kb.record(make_entry(card,second,allow_synthetic=True))
    similar=export_card(root/'similar',first,query=True);unrelated=export_card(root/'unrelated',first,unrelated=True)
    hit=kb.search_and_recommend(similar);miss=kb.search_and_recommend(unrelated)
    assert 'experiment' in hit['knowledge'] and hit['analysis']['recommendation'] is not None
    assert 'reason' in miss['knowledge'] and miss['analysis'] is None
    write(root/'hit.json',hit);write(root/'miss.json',miss)
    write(root/'demo.json',{'evidence_kind':'synthetic-fixture-not-model-results','network_calls':0,'model_calls':0,
        'threshold':.8,'threshold_scope':'fixture only, not a production recommendation','calibrated':False,'records':2})
    return root


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    result=demo(p.parse_args().output)
    print('Synthetic demo passed: two entries, Hit + recommendation, Miss; zero network/model calls. '+str(result))
