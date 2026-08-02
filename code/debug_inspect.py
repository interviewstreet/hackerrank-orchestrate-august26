import pprint
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from data import loader
from media import cache as media_cache
from decision import policy
from retrieval import evidence as evidence_mod

bundle = loader.load_all_csvs()
import pandas as pd
sample = pd.read_csv(Path(__file__).resolve().parent.parent / 'dataset' / 'sample_messages.csv', dtype=str)
# change this ID to inspect other sample rows
TARGET = 'sample_msg_047'
row = sample[sample['message_id']==TARGET].to_dict('records')[0]
msg = {k: (v if not (v is None) else '') for k, v in row.items()}
# normalize fields expected by pipeline
msg['forwarded_count'] = msg.get('forwarded_count', 0)
text_for_analysis = ''
# resolve text using resolve_text logic
caption = str(msg.get('message_text','') or '')
media_type = str((msg.get('media_type') or '')).strip()
if media_type in ('image','voice'):
    media_id = str(msg.get('media_id') or '')
    file_path = bundle.get_media_path(media_type, media_id)
    cache = media_cache.load_cache()
    media_text = str(media_cache.get_media_text(media_type, media_id, file_path, rebuild=False, cache=cache) or '')
    text_for_analysis = ' '.join(t for t in (caption, media_text) if t).strip()
else:
    text_for_analysis = caption

# gather intermediate signals
conversation_type = msg.get('conversation_type','')
biz = bundle.get_business(msg.get('business_id'))
user_row = bundle.get_user(msg.get('user_id'))
ub_history = bundle.get_user_business_history(msg.get('user_id'), msg.get('business_id'))
engagement = policy.rs.user_engagement_baseline(user_row)

forwarded_count = int(float(msg.get('forwarded_count') or 0))
injection_attempt = policy.risk.prompt_injection_attempt(text_for_analysis)
scam = policy.risk.scam_signal(text_for_analysis, domain_mismatch=policy.st.business_trust(biz).get('domain_mismatch',False), is_new_domain=False, verified=policy.st.business_trust(biz).get('verified',False))
spam = policy.risk.spam_signal(text_for_analysis, forwarded_count, is_business=(conversation_type=='business'), verified=policy.st.business_trust(biz).get('verified',False))

print('message_id:', msg.get('message_id'))
print('text_for_analysis:', repr(text_for_analysis))
print('conversation_type:', conversation_type)
print('business trust:', policy.st.business_trust(biz))
print('ub_history allows_promotions:', ub_history)
print('engagement:', engagement)
print('spam signals:', spam)
print('scam signals:', scam)

decision = policy.decide(msg, text_for_analysis, bundle, [])
print('\nFinal decision:')
pp = pprint.PrettyPrinter(indent=2)
pp.pprint(decision)
