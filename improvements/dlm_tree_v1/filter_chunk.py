"""Clear standalone chitchat and keep sentence IDs through session-safe chunking."""
from collections import Counter
import math
import random
import re

from .config import DATA, SEED, read, rows, dump, save, table

SOCIAL = set("""hi hey hello there morning afternoon evening how are you doing today
i i'm im am me my we us your thanks thank thankyou many much very so really wow
great good cool awesome interesting nice amazing wonderful fantastic beautiful
exciting fun lovely happy glad sorry hear about that sounds it's its it is was
a an the too well and of to for in oh ah ok okay ooh yeah yes yep sure right
absolutely totally definitely haha lol bye goodbye see later take care luck
that's thats like love this such can just what have been going on with up
congratulations congrats goodnight no problem welcome fine not bad pretty
do did hope all as always would be must indeed of course understand agree
know true exactly please keep will can't wait tell more friend again""".split())
STOP = SOCIAL
WORDS = re.compile(r"[\w']+")
PURE_CHITCHAT = frozenset({
    'hi', 'hello', 'hey', 'hi there', 'hello there', 'hey there',
    'oh', 'ah', 'ooh', 'wow', 'oh wow', 'haha', 'lol',
    'ok', 'okay', 'yeah', 'yes', 'yep', 'sure',
    'thanks', 'thank you', 'thanks so much', 'thank you so much',
    'many thanks', 'bye', 'goodbye',
})


def words(text):
    return WORDS.findall(text.split(':', 1)[-1].lower().replace('’', "'"))


def fit():
    counts = Counter()
    for conv in rows(DATA/'train_convs.jsonl'):
        for sent in conv:
            counts.update(words(sent))
    total = sum(counts.values())
    return {w: -math.log(n/total) for w, n in counts.items()}


def pure_chitchat(sentence):
    body = sentence.split(':', 1)[-1]
    return (not any(c.isdigit() for c in sentence)
            and re.fullmatch(r'[a-zA-Z\s.!?,]+', body) is not None
            and ' '.join(words(sentence)) in PURE_CHITCHAT)


def chitchat_pool():
    candidates = {}
    for conv in rows(DATA/'train_convs.jsonl'):
        for sentence in conv:
            text = sentence.split(':', 1)[-1].strip()
            tokens = words(sentence)
            if (2 <= len(tokens) <= 12 and not any(c.isdigit() for c in text)
                    and set(tokens) <= SOCIAL):
                candidates.setdefault(tuple(tokens), text)
    pool = list(candidates.values())
    return random.Random(SEED).sample(pool, min(3000, len(pool)))


def split_sentence(text, token_count, limit):
    if token_count(text) <= limit:
        yield text
        return
    middle = len(text) // 2
    if not middle:
        raise ValueError('One character exceeds the event token limit')
    # Prefer a nearby word boundary while preserving every character.
    space = text.rfind(' ', middle // 2, middle)
    if space >= 0:
        middle = space + 1
    yield from split_sentence(text[:middle], token_count, limit)
    yield from split_sentence(text[middle:], token_count, limit)


def chunks(records, tokenizer, idf=None, cutoff=None):
    # The optional arguments preserve the caller interface from density-based filtering.
    limit = 96

    def token_count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    result = []
    buf, keys, topic = [], [], set()
    previous = None

    def flush():
        if buf:
            c, session, date = previous
            result.append(dict(conv=c, session=session, date=date, ids=list(keys),
                               blocks=sorted({i//16 for i in keys}), text='\n'.join(buf)))
            buf.clear()
            keys.clear()
            topic.clear()

    for c, session, date, i, sentence in records:
        if pure_chitchat(sentence):
            continue
        if previous != (c, session, date):
            flush()
        previous = c, session, date
        for line in split_sentence(sentence, token_count, limit):
            terms = set(words(line)) - STOP
            joined = '\n'.join(buf+[line])
            if buf and (keys[-1] == i or token_count(joined) > limit
                        or (len(buf)>=3 and terms and topic.isdisjoint(terms) and '?' not in buf[-1])):
                flush()
            buf.append(line)
            keys.append(i)
            topic.update(terms)
    flush()
    return result


def msc(split):
    n = 0
    for c, conv in enumerate(rows(DATA/f'{split}_convs.jsonl')):
        for sent in conv:
            yield c, 0, '', n, sent
            n += 1


def locomo():
    sentences = read(DATA/'test_sents.json')
    for block in read(DATA/'locomo_block_time.json')['blocks']:
        for j, session in enumerate(block['sentence_sessions']):
            i = 16*block['block']+j
            yield block['conv'], session, block['sessions'][str(session)], i, sentences[i]


def audit(run):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(read(run/'models.json')['base'], trust_remote_code=True,
                                        local_files_only=True)
    idf = fit()
    pool = chitchat_pool()
    save(run/'msc_information.json', idf)
    save(run/'msc_chitchat_pool.json', pool)
    save(run/'filter_policy.json', dict(source='frozen pure-chitchat phrases',
                                        phrases=sorted(PURE_CHITCHAT),
                                        pool_source='MSC train', pool_minimum=500,
                                        evidence_minimum=.98))
    gold = [i for qa in rows(DATA/'locomo_qa_blocks.jsonl') for i in qa['sent_ids']]
    items = list(locomo())
    blocks = chunks(items, tok)
    kept = {i for block in blocks for i in block['ids']}
    hits = sum(i in kept for i in gold)
    unique_gold = set(gold)
    stats = dict(sentences=len(items), kept=len(kept),
                 removed_rate=1-len(kept)/len(items), evidence=len(gold),
                 evidence_kept=hits, retention=hits/len(gold),
                 unique_retention=len(kept.intersection(unique_gold))/len(unique_gold),
                 events=len(blocks), chitchat_pool_count=len(pool))
    passed = min(stats['retention'], stats['unique_retention']) >= .98 and len(pool) >= 500
    save(run/'filter_audit.json', dict(**stats, attempts=[stats], passed=passed))
    table(run/'filter_audit.csv', [dict(**stats, passed=passed)])
    dump(run/'locomo.jsonl', blocks)
    for split in ['train', 'valid']:
        dump(run/f'{split}.jsonl', chunks(msc(split), tok))
    if not passed:
        raise RuntimeError('Stage 1 filter gate failed: '+str(stats))
