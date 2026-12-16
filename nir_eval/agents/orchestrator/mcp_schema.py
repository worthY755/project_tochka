"""Bounded JSON Schema subset for MCP arguments; unsupported assertions fail closed."""
import math
from ...business.schema import ValidationError,canonical

ANNOTATIONS={'title','description','default','examples','$schema','$id','$comment'}
ASSERTIONS={'type','properties','required','additionalProperties','enum','const','minimum','maximum',
    'exclusiveMinimum','exclusiveMaximum','minLength','maxLength','minItems','maxItems','items','uniqueItems',
    'minProperties','maxProperties','anyOf','oneOf','allOf','not'}
TYPES={'object','array','string','number','integer','boolean','null'}


def check_schema(schema,depth=0):
    if type(schema) is bool:return
    if not isinstance(schema,dict) or depth>24:raise ValidationError('Invalid or excessively nested MCP schema')
    if schema.keys()-(ANNOTATIONS|ASSERTIONS):raise ValidationError('Unsupported MCP schema keyword; tool will not execute')
    kind=schema.get('type')
    if kind is not None:
        kinds=kind if isinstance(kind,list) else [kind]
        if not kinds or any(not isinstance(k,str) or k not in TYPES for k in kinds):raise ValidationError('Invalid MCP schema type')
    props=schema.get('properties',{})
    if not isinstance(props,dict) or len(props)>100:raise ValidationError('Invalid MCP schema properties')
    for child in props.values():check_schema(child,depth+1)
    required=schema.get('required',[])
    if not isinstance(required,list) or any(not isinstance(k,str) for k in required) or len(set(required))!=len(required):raise ValidationError('Invalid required keys')
    if 'additionalProperties' in schema:check_schema(schema['additionalProperties'],depth+1)
    if 'items' in schema:check_schema(schema['items'],depth+1)
    if 'not' in schema:check_schema(schema['not'],depth+1)
    for name in ['anyOf','oneOf','allOf']:
        if name in schema:
            if not isinstance(schema[name],list) or not 1<=len(schema[name])<=20:raise ValidationError('Invalid MCP schema alternatives')
            for child in schema[name]:check_schema(child,depth+1)
    for name in ['minimum','maximum','exclusiveMinimum','exclusiveMaximum']:
        if name in schema and (type(schema[name]) not in (int,float) or not math.isfinite(schema[name])):raise ValidationError('Invalid numeric constraint')
    for name in ['minLength','maxLength','minItems','maxItems','minProperties','maxProperties']:
        if name in schema and (type(schema[name]) is not int or not 0<=schema[name]<=1000000):raise ValidationError('Invalid size constraint')
    if 'uniqueItems' in schema and type(schema['uniqueItems']) is not bool:raise ValidationError('Invalid uniqueness constraint')
    if 'enum' in schema and (not isinstance(schema['enum'],list) or not schema['enum']):raise ValidationError('Invalid MCP schema enum')
    canonical(schema)


def matches_type(value,kind):
    return {'object':isinstance(value,dict),'array':isinstance(value,list),'string':isinstance(value,str),
        'number':type(value) in (int,float),'integer':type(value) is int or type(value) is float and value.is_integer(),
        'boolean':type(value) is bool,'null':value is None}[kind]


def validate(value,schema,depth=0):
    if depth==0:
        check_schema(schema)
        if len(canonical(value).encode('utf-8'))>200000:raise ValidationError('MCP arguments exceed 200KB')
    if depth>32:raise ValidationError('MCP arguments exceed nesting limit')
    if schema is True:return
    if schema is False:raise ValidationError('MCP schema rejects arguments')
    kind=schema.get('type')
    if kind is not None and not any(matches_type(value,k) for k in (kind if isinstance(kind,list) else [kind])):raise ValidationError('MCP argument type mismatch')
    if 'const' in schema and not equal(value,schema['const']):raise ValidationError('MCP const mismatch')
    if 'enum' in schema and not any(equal(value,x) for x in schema['enum']):raise ValidationError('MCP enum mismatch')
    if isinstance(value,dict):
        if not set(schema.get('required',[]))<=value.keys():raise ValidationError('Missing required MCP arguments')
        for name,child in value.items():
            if name in schema.get('properties',{}):validate(child,schema['properties'][name],depth+1)
            elif 'additionalProperties' in schema:validate(child,schema['additionalProperties'],depth+1)
        size_limits(value,schema,'Properties')
    elif isinstance(value,list):
        size_limits(value,schema,'Items')
        if schema.get('uniqueItems'):
            if len(value)>1000:raise ValidationError('MCP uniqueness check exceeds limit')
            if any(equal(x,y) for i,x in enumerate(value) for y in value[i+1:]):raise ValidationError('Duplicate MCP array items')
        if 'items' in schema:
            for child in value:validate(child,schema['items'],depth+1)
    elif isinstance(value,str):size_limits(value,schema,'Length')
    elif type(value) in (int,float):
        if not math.isfinite(value):raise ValidationError('Nonfinite MCP number')
        for name,bad in [('minimum',lambda n:value<n),('maximum',lambda n:value>n),
                         ('exclusiveMinimum',lambda n:value<=n),('exclusiveMaximum',lambda n:value>=n)]:
            if name in schema and bad(schema[name]):raise ValidationError('MCP numeric bound violated')
    for name in ['anyOf','oneOf','allOf']:
        if name in schema:
            passed=0
            for child in schema[name]:
                try:validate(value,child,depth+1);passed+=1
                except ValidationError:pass
            if name=='anyOf' and passed==0 or name=='oneOf' and passed!=1 or name=='allOf' and passed!=len(schema[name]):
                raise ValidationError('MCP schema alternatives rejected arguments')
    if 'not' in schema:
        try:validate(value,schema['not'],depth+1)
        except ValidationError:return
        raise ValidationError('MCP negated schema matched')


def size_limits(value,schema,suffix):
    for prefix,bad in [('min',lambda n:len(value)<n),('max',lambda n:len(value)>n)]:
        if prefix+suffix in schema and bad(schema[prefix+suffix]):raise ValidationError('MCP size constraint violated')


def equal(left,right):
    if type(left) in (int,float) and type(right) in (int,float):return left==right
    if type(left) is not type(right):return False
    if isinstance(left,list):return len(left)==len(right) and all(equal(x,y) for x,y in zip(left,right))
    if isinstance(left,dict):return left.keys()==right.keys() and all(equal(left[k],right[k]) for k in left)
    return left==right
