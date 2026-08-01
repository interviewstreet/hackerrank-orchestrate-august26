import pandas as pd
import os

print("=" * 60)
print("📱 WhatsApp Notification Router")
print("=" * 60)

# Load all datasets
def load_csv(filename):
    path = f'dataset/{filename}'
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()

print("\n📊 Loading datasets...")
messages = load_csv('messages.csv')
users = load_csv('users.csv')
groups = load_csv('groups.csv')
group_members = load_csv('group_members.csv')
business_accounts = load_csv('business_accounts.csv')
message_events = load_csv('message_events.csv')
print(f"✅ Loaded {len(messages)} messages")

# Build lookup tables
user_open_rates = {}
for _, row in message_events.iterrows():
    if row.get('action') == 'opened':
        user_open_rates[row['user_id']] = user_open_rates.get(row['user_id'], 0) + 1

muted_groups = set()
for _, row in group_members.iterrows():
    if row.get('muted', False):
        muted_groups.add(row['group_id'])

trusted_users = set()
for user_id, count in user_open_rates.items():
    if count > 10:
        trusted_users.add(user_id)

trusted_businesses = set()
for _, row in business_accounts.iterrows():
    if row.get('verified', False) and row.get('reports', 0) < 5:
        trusted_businesses.add(row['business_id'])

print(f"🔍 Trusted users: {len(trusted_users)}")
print(f"🔍 Muted groups: {len(muted_groups)}")

# Classification function
def classify_message(row):
    text = str(row.get('message_text', '')).lower()
    scam_words = ['bank', 'money', 'otp', 'password', 'claim', 'won', 'lottery']
    urgent_words = ['emergency', 'help', 'urgent', 'hospital', 'accident']
    user_id = row.get('user_id')
    sender = row.get('sender_user_id')
    
    # SCAM
    if any(w in text for w in scam_words) and sender not in trusted_users:
        return 'mute', 'scam', 'Scam content', 0.95, 'none'
    
    # EMERGENCY
    if any(w in text for w in urgent_words):
        return 'notify', 'urgent', 'Emergency', 0.95, 'none'
    
    # MENTION
    if '@' + str(user_id) in text:
        return 'notify', 'urgent', 'Mentioned', 0.90, 'none'
    
    # PERSONAL
    if row.get('conversation_type') == 'personal':
        if sender in trusted_users:
            return 'notify', 'personal', 'Trusted sender', 0.85, 'none'
        return 'digest', 'personal', 'Regular message', 0.70, 'none'
    
    # GROUP
    if row.get('conversation_type') == 'group':
        if row.get('group_id') in muted_groups:
            return 'mute', 'event', 'Muted group', 0.90, 'none'
        return 'digest', 'event', 'Group message', 0.70, 'none'
    
    # BUSINESS
    if row.get('conversation_type') == 'business':
        if row.get('business_id') in trusted_businesses:
            return 'digest', 'business_update', 'Trusted business', 0.75, 'none'
        return 'mute', 'promotion', 'Untrusted business', 0.85, 'none'
    
    # MEDIA
    if row.get('media_type') == 'voice':
        return 'notify', 'urgent', 'Voice note', 0.80, 'none'
    if row.get('media_type') == 'image':
        return 'digest', 'event', 'Image', 0.70, 'none'
    
    # DEFAULT
    return 'digest', 'unknown', 'Default', 0.50, 'none'

# Generate predictions
results = []
for _, row in messages.iterrows():
    action, msg_type, reason, conf, evidence = classify_message(row)
    results.append({
        'message_id': row['message_id'],
        'action': action,
        'message_type': msg_type,
        'reason': reason,
        'confidence': conf,
        'evidence_message_ids': evidence
    })

output = pd.DataFrame(results)
output.to_csv('dataset/output.csv', index=False)

print(f"\n✅ Saved predictions to dataset/output.csv")
print("\n📊 Results:")
print(output['action'].value_counts())

print("\n" + "=" * 60)
print("🏆 Submission ready!")
print("=" * 60)
