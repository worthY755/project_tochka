"""No new scoring formula: aggregate and select through existing engine code."""
from pathlib import Path
from ...business_selection import load_business_evidence
from ...experiment import compare_runs
from ...business.schema import ValidationError
from ..common import read,sha


def collect(experiment,policy,*,validation_only=False):
    root=Path(experiment).resolve();manifest=read(root/'experiment-manifest.json')
    names=manifest.get('runs',[])
    if manifest.get('state')!='completed':
        return {'schema_version':'business-experiment-v1','policy':policy,'status':'unknown_due_to_interruption',
                'selected':None,'tied':[],'candidates':None,'eligible_count':None,
                'sources':[{'run':name,'manifest_sha256':sha(root/name/'manifest.json')} for name in names if (root/name/'manifest.json').exists()],
                'warnings':['Run interrupted: quality, cost and completeness are unknown. Explicit resume may incur additional cost.']}
    if names!=manifest.get('planned_runs') or not names:raise ValidationError('Incomplete runner plan')
    result=compare_runs([root/name for name in names],policy,allow_validation=validation_only)
    result['validation_only']=validation_only
    if validation_only:result['warnings'].append('Validation demo: no model inference, performance metrics are unknown.')
    return result


def runrecord(experiment,policy,*,validation_only=False):
    result=collect(experiment,policy,validation_only=validation_only)
    return {'schema_version':'agents-runrecord-v1','output_path':str(Path(experiment).resolve()),
        'state':read(Path(experiment)/'experiment-manifest.json')['state'],
        'per_config_stats':result['candidates'],'selection':result}
