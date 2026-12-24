import re,collections,difflib
from .common import parse
from .frozen.frozen_diagnosis.semantics import strip_prefix,unit

def code_details(row,hyp):
    expected=row['facts']['value'];body=strip_prefix(hyp);parsed=parse(hyp);candidates=[]
    if parsed and parsed['relation']=='identifier' and parsed['value'] is not None:candidates.append(parsed['value'])
    for m in re.finditer(r'\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]+\b',body):
        token=m.group()
        if re.fullmatch(r'\d+(?:kg|usd|eur|dollars?|euros?|kilograms?)',token,re.I):continue
        if token not in candidates:candidates.append(token)
    exact=re.search(r'(?<!\w)'+re.escape(expected)+r'(?!\w)',body) is not None
    extra=[x for x in candidates if x!=expected];kind='correct' if exact and not extra else 'correct_with_extra' if exact else 'missing' if not candidates else 'multiple_candidates' if len(candidates)>1 else 'substitution'
    diff=[]
    if len(candidates)==1 and not exact:
        c=candidates[0]
        if c.casefold()==expected.casefold():kind='case_change'
        elif len(c)!=len(expected):kind='length_or_leading_zero_change'
        diff=[dict(op=tag,expected_span=[i,j],predicted_span=[a,b],expected=expected[i:j],predicted=c[a:b]) for tag,i,j,a,b in difflib.SequenceMatcher(None,expected,c,autojunk=False).get_opcodes() if tag!='equal']
    return dict(candidate_extraction='closed_grammar' if parsed and parsed['relation']=='identifier' else 'mixed_alphanumeric_token_heuristic',expected=expected,predicted_candidates=candidates,exact=exact,extra_candidates=extra,error_type=kind,character_edits=diff,expected_has_leading_zero=bool(re.search(r'^[A-Za-z]0',expected)))

def unit_tokens(text):return [unit(m.group()) for m in re.finditer(r'[$€]|(?<![A-Za-z])(?:dollars?|USD|euros?|EUR|kg|kilograms?)(?![A-Za-z])',strip_prefix(text),re.I)]
def unit_details(row,hyp):
    expected={'payment':'usd','rice_transfer':'kg','debt':'eur'}.get(row['facts']['relation'])
    if expected is None:return None
    tokens=unit_tokens(hyp);correct=expected in tokens;extra=list((collections.Counter(tokens)-collections.Counter([expected])).elements());missing=not correct
    return dict(expected=expected,predicted=tokens,correct=correct,extra=extra,error_type='missing' if not tokens else 'wrong_unit' if missing else 'correct_with_extra' if extra else 'correct',complete_semantics='separately supported_correct/supported_wrong/pending; unit presence is not full-fact accuracy')
