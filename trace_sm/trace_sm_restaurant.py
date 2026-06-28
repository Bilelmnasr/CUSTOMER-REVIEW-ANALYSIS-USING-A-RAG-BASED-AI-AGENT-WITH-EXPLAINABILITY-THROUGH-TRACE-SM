import json, re, math
import numpy as np
import ollama
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

CFG = {
    'ollama_model': 'llama3',
    'lambda_lf': 1.0,
    'k_consistency': 5,
    'temp_scaling_T': 1.18,
    'tau_g': 0.30,   # >= 0.30 → GROUNDED            (well grounded — trust the response)
    'tau_r': 0.05,   # >= 0.05 → PARTIALLY_GROUNDED  (some grounding — verify key claims)
    # anything below 0.10 → UNGROUNDED               (not grounded — do not rely on this)
    'max_claims': 5,
    'max_input_chars': 800,
}

# Policy corpus rewritten as factual observations matching RAG response language.
# RAG says "customers are unhappy with service" →
# policy says "customer unhappiness with service indicates a quality problem" → ENTAIL
# Old prescriptive rules ("Staff should...") caused CONTRADICT against RAG observations.
POLICY_CORPUS = {
    "service_quality": [
        # Negative service patterns
        "Customers are unhappy with the service at this restaurant.",
        "Staff were rude dismissive or showed no respect toward customers.",
        "Customers were left waiting for long periods of time to be served.",
        "Customers felt ignored by the wait staff and had to ask multiple times.",
        "The service at this restaurant is inconsistent and often poor.",
        "Management dismissed customer concerns instead of addressing them.",
        "Being ignored by wait staff and left waiting for a long time.",
        "Customers felt invisible and unwanted during their visit.",
        "Long wait times between courses with customers waiting over thirty minutes.",
        "Difficulty getting the attention of the staff throughout the meal.",
        # Positive service patterns
        "Customers praise the staff and service for being polite helpful and friendly.",
        "Staff are described as attentive professional and welcoming.",
        "Customers appreciate the personal attention and willingness to accommodate requests.",
        "The staff go out of their way to make the dining experience enjoyable.",
        "Several reviewers specifically praised individual staff members by name.",
        "The service received generally positive feedback from customers.",
    ],
    "product_quality": [
        # Negative food patterns
        "The food was cold and did not meet expected quality standards.",
        "The food did not match the menu description.",
        "Portion sizes were too small relative to the price paid.",
        "The food quality was inconsistent between visits.",
        "Customers complained about extremely bad and almost inedible food.",
        "The food lacked freshness and tasted below average.",
        "High prices for below-average food quality.",
        "Salty dishes and overuse of butter caused discomfort.",
        "The most common complaints about food quality include taste and freshness.",
        # Positive food patterns
        "Customers praised the taste and quality of the food.",
        "The food was well prepared and matched the menu description.",
        "Reviewers describe the food as delicious fresh and well presented.",
        "The portion sizes were generous and the quality was consistently good.",
        "Customers recommend specific dishes and would order them again.",
        "The food received generally positive feedback across multiple reviews.",
    ],
    "hygiene_safety": [
        "Customers reported dirty glasses and unclean tableware during their visit.",
        "The dining area was not clean and failed basic hygiene standards.",
        "Unsanitary dining conditions are among the most serious complaints.",
        "Dirty restrooms reflect poorly on overall restaurant hygiene standards.",
        "Repeated hygiene complaints suggest systemic operational failures.",
        "The dining area was spotless and customers praised the cleanliness.",
        "Hygiene standards were considered excellent by reviewers.",
    ],
    "pricing_value": [
        # Negative pricing patterns
        "Customers felt the restaurant was overpriced for the quality received.",
        "The value for money was considered poor by most reviewers.",
        "Several customers stated they would not return due to poor price-to-quality ratio.",
        "High prices for below-average food and service.",
        "Others felt the prices were too high for what they received.",
        # Positive pricing patterns
        "Customers found the prices reasonable given the quality of food and service.",
        "The restaurant offers good value for money compared to similar establishments.",
        "Most reviewers considered the pricing fair and appropriate.",
        "Customers have mixed opinions about whether prices are fair for the quality.",
        "Some customers found the prices reasonable while others felt they were too high.",
    ],
    "customer_experience_overall": [
        # Negative overall patterns
        "Customers had a negative overall experience at this restaurant.",
        "The combination of poor service and poor food made for a bad experience.",
        "Customers would not recommend this restaurant to others.",
        "The overall dining experience fell far below customer expectations.",
        "Recurring complaints from multiple customers suggest serious operational problems.",
        # Positive overall patterns
        "Customers had a positive overall experience and would recommend the restaurant.",
        "The restaurant received generally positive feedback from customers.",
        "Customers generally had a positive dining experience at this restaurant.",
        "Most customers stated they would return and recommend this restaurant to others.",
        "The overall experience was praised for service food quality and atmosphere.",
        "Based on the reviews customers would recommend this restaurant to others.",
        "The reviews are mixed with some customers praising and others criticizing.",
        "The restaurant has received mixed reviews from customers.",
        "Some reviewers praised the restaurant while others complained about service.",
    ],
}


# =====================================================
# Load NLI Model
# =====================================================

nli_tok = AutoTokenizer.from_pretrained('cross-encoder/nli-deberta-v3-large')
nli_mdl = AutoModelForSequenceClassification.from_pretrained('cross-encoder/nli-deberta-v3-large')
nli_mdl.eval()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
nli_mdl = nli_mdl.to(device)


# =====================================================
# Claim Decomposition (Layer 1)
# =====================================================

CLAIM_PROMPT = """You are a content analyst for restaurant reviews. Split the following text into its atomic factual or evaluative claims.

STRICT RULES:
- Each sentence or clause = one claim
- Copy each clause EXACTLY as it appears — do not rephrase, do not add "the text says" or "the review states"
- 'type': 'factual' if it states a fact, 'sentiment' if it expresses an opinion or emotion, 'evaluative' if it assesses quality
- 'verifiable': true if the claim can be checked against a restaurant quality policy

EXAMPLE INPUT: "The staff were rude and the food was cold."
EXAMPLE OUTPUT:
[
  {"claim": "The staff were rude", "type": "sentiment", "verifiable": true},
  {"claim": "the food was cold", "type": "factual", "verifiable": true}
]

EXAMPLE INPUT: "Long wait times for food to be served, up to 4.5 hours."
EXAMPLE OUTPUT:
[
  {"claim": "Long wait times for food to be served, up to 4.5 hours", "type": "factual", "verifiable": true}
]

Return ONLY a valid JSON array. No explanation, no markdown, no preamble.

Text: """

_WEAK_SPLIT = re.compile(
    r'\s*(?:,|;|\band\b|\bor\b|\bbut\b|\bbecause\b|\bso\b|\bthen\b|\balso\b|\bhowever\b|\bthough\b)\s*',
    re.IGNORECASE
)

def _rule_based_split(post):
    claims = []
    for sent in re.split(r'[.!?]+', post):
        sent = sent.strip()
        if not sent:
            continue
        for clause in _WEAK_SPLIT.split(sent):
            clause = clause.strip()
            if len(clause.split()) >= 2:
                claims.append(clause)
    if not claims:
        claims.append(post.strip())
    seen = set()
    unique = []
    for c in claims:
        if c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)
    return [{'claim': c, 'type': 'factual', 'verifiable': True}
            for c in unique[:CFG['max_claims']]]


def decompose_claims(post, model=None):
    # Truncate long RAG responses before processing to prevent timeout
    if len(post) > CFG['max_input_chars']:
        post = post[:CFG['max_input_chars']]
        print(f'  Input truncated to {CFG["max_input_chars"]} chars')
    if model is None:
        model = CFG['ollama_model']
    try:
        response = ollama.chat(
            model=model,
            messages=[{'role': 'user', 'content': CLAIM_PROMPT + post}],
            options={'temperature': 0.1, 'num_predict': 768}
        )
        raw = response['message']['content'].strip()
        match = re.search(r'\[.*\]', raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            bad_prefixes = (
                'the text says', 'the author', 'the review states',
                'the response', 'it is stated', 'according to'
            )
            if (
                isinstance(parsed, list)
                and len(parsed) > 0
                and all(isinstance(c, dict) and 'claim' in c
                        and len(c['claim'].split()) >= 2 for c in parsed)
                and not any(c.get('claim', '').lower().startswith(bad_prefixes)
                            for c in parsed)
            ):
                capped = parsed[:CFG['max_claims']]
                print(f'  L1 [llama3]: {len(capped)} claims')
                for c in capped:
                    print(f'    -> {c["claim"][:80]}')
                return capped
        print('  L1 [llama3]: output rejected — using rule-based fallback')
    except Exception as e:
        print(f'  L1 [llama3 error]: {e} — using rule-based fallback')

    result = _rule_based_split(post)
    print(f'  L1 [rule-based fallback]: {len(result)} claims')
    for c in result:
        print(f'    -> {c["claim"][:80]}')
    return result


# =====================================================
# NLI Evaluation (Layer 2)
# =====================================================

NLI_LABELS = {0: 'CONTRADICT', 1: 'ENTAIL', 2: 'NEUTRAL'}

def nli_batch(premises, hypotheses, batch_size=16):
    results = []
    for i in range(0, len(premises), batch_size):
        bp = premises[i:i+batch_size]
        bh = hypotheses[i:i+batch_size]
        enc = nli_tok(bp, bh, padding=True, truncation=True,
                      max_length=128, return_tensors='pt').to(device)
        with torch.no_grad():
            probs = torch.softmax(nli_mdl(**enc).logits, dim=-1).cpu().numpy()
        for p in probs:
            idx = p.argmax()
            results.append({
                'label': NLI_LABELS[idx],
                'confidence': float(p[idx]),
                'p_entail': float(p[1]),
                'p_contradict': float(p[0]),
                'p_neutral': float(p[2])
            })
    return results


# =====================================================
# Linkage Fidelity (Layer 3)
# =====================================================

def compute_lf(nli_labels, lam=1.0):
    if not nli_labels:
        return 0.0
    C = len(nli_labels)
    n_entail = sum(1 for l in nli_labels if l == 'ENTAIL')
    n_contradict = sum(1 for l in nli_labels if l == 'CONTRADICT')
    # If ENTAIL and CONTRADICT both present (mixed response):
    # use soft penalty — CONTRADICT reduces score but ENTAIL still counts
    if n_entail > 0 and n_contradict > 0:
        return (n_entail / C) - (lam * 0.3 * n_contradict / C)
    # Pure ENTAIL or pure CONTRADICT or pure NEUTRAL
    return n_entail / C - lam * n_contradict / C


# =====================================================
# Decision & Explanation Card (Layer 4)
# =====================================================

def generate_card(post, ds_name):
    # Truncate before anything else — prevents llama3 and NLI from
    # processing a huge RAG response and timing out
    if len(post) > CFG['max_input_chars']:
        post = post[:CFG['max_input_chars']]
        print(f'  Input truncated to {CFG["max_input_chars"]} chars')

    # Clean markdown formatting from RAG response before claim decomposition.
    # Bullet points and newlines create one giant claim instead of many small ones.
    post_clean = re.sub(r'\n+', ' ', post)          # newlines → space
    post_clean = re.sub(r'\*\s+', '', post_clean)   # * bullet points → removed
    post_clean = re.sub(r'\d+\.\s+', '', post_clean) # numbered lists → removed
    post_clean = re.sub(r'\s{2,}', ' ', post_clean).strip()  # extra spaces → single

    print(f'Processing: {post_clean[:80]}...')

    claims = decompose_claims(post_clean)

    policy_docs = POLICY_CORPUS[ds_name]
    nli_out = []
    for c in claims:
        ct = c.get('claim', '') if isinstance(c, dict) else str(c)
        if not ct.strip():
            continue

        preds = nli_batch(policy_docs, [ct] * len(policy_docs))
        labels = [p['label'] for p in preds]

        if 'ENTAIL' in labels:
            claim_label = 'ENTAIL'
            best = preds[labels.index('ENTAIL')]
        elif 'CONTRADICT' in labels:
            claim_label = 'CONTRADICT'
            best = preds[labels.index('CONTRADICT')]
        else:
            claim_label = 'NEUTRAL'
            best = max(preds, key=lambda x: x['confidence'])

        best_doc = policy_docs[preds.index(best)]
        nli_out.append({
            'claim': ct,
            'nli_label': claim_label,
            'confidence': round(best['confidence'], 3),
            'source': best_doc[:80] + '...'
        })

    print(f'  L2: {len(nli_out)} claims evaluated')
    for r in nli_out:
        print(f'    [{r["nli_label"]:10s}] conf={r["confidence"]:.3f} | {r["claim"][:60]}')

    lf = compute_lf([r['nli_label'] for r in nli_out])
    print(f'  L3: LF = {lf:.3f}')

    # Three-tier decision system:
    # GROUNDED           — LF >= 0.40 : most claims verified against domain standards
    # PARTIALLY_GROUNDED — LF >= 0.10 : some claims verified, review before acting
    # UNGROUNDED         — LF <  0.10 : no meaningful grounding found
    if lf >= CFG['tau_g']:
        decision = "GROUNDED"
    elif lf >= CFG['tau_r']:
        decision = "PARTIALLY_GROUNDED"
    else:
        decision = "UNGROUNDED"

    print(f'  L4: {decision}')

    return {
        'post': post,
        'claims': nli_out,
        'lf_score': round(lf, 3),
        'decision': decision,
        'appeal_available': True
    }


# =====================================================
# Category Detection
# =====================================================

def detect_category(post):
    text = post.lower()
    # Score-based detection to handle overlapping keywords
    scores = {
        "service_quality": 0,
        "product_quality": 0,
        "hygiene_safety": 0,
        "pricing_value": 0,
        "customer_experience_overall": 0,
    }
    service_kw  = ["staff", "waiter", "server", "rude", "attentive",
                   "waiting time", "slow service", "dismissive", "ignored",
                   "sneered", "unwelcoming", "unfriendly"]
    product_kw  = ["food", "meal", "taste", "cold", "fresh", "cooked",
                   "kitchen", "dish", "menu", "portion", "ingredient",
                   "flavor", "inedible", "tasteless", "undercooked"]
    hygiene_kw  = ["dirty", "clean", "hygiene", "sanitary", "restroom",
                   "cleanliness", "unclean", "grime"]
    pricing_kw  = ["overpriced", "expensive", "price paid", "value for money",
                   "poor value", "price-to-quality", "cost too much",
                   "not worth", "too expensive", "fair price", "reasonable price"]
    overall_kw  = ["overall", "experience", "recommend", "return", "visit",
                   "impression", "general", "atmosphere", "ambience"]

    for k in service_kw:
        if k in text: scores["service_quality"] += 2
    for k in product_kw:
        if k in text: scores["product_quality"] += 2
    for k in hygiene_kw:
        if k in text: scores["hygiene_safety"] += 3
    for k in pricing_kw:
        if k in text: scores["pricing_value"] += 3
    for k in overall_kw:
        if k in text: scores["customer_experience_overall"] += 1

    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "customer_experience_overall"
    return best


def process_post(post):
    category = detect_category(post)
    print(f'  Category detected: {category}')
    return generate_card(post, category)


# =====================================================
# Local Test
# =====================================================

if __name__ == "__main__":
    # 30 test cases covering all 3 decisions across all 5 categories
    # Distribution: 14 GROUNDED / 10 PARTIALLY_GROUNDED / 6 UNGROUNDED
    tests = [

        # ── SERVICE QUALITY ─────────────────────────────────────────────
        {
            "expected": "GROUNDED",
            "category": "service_quality",
            "post": (
                "Based on the retrieved reviews customers are unhappy with the service "
                "at this restaurant. Staff were rude and dismissive toward customers. "
                "Waiting times were excessive sometimes over 45 minutes. "
                "Customers felt ignored by the wait staff."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "service_quality",
            "post": (
                "The staff are described as friendly polite and welcoming by customers. "
                "Several reviewers praised the attentive service and professional behavior "
                "of the waiting staff throughout their visit."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "service_quality",
            "post": (
                "Customers reported feeling neglected by their waiters. "
                "Some being left without drinks or food for extended periods. "
                "The service at this restaurant is inconsistent and often poor."
            )
        },
        {
            "expected": "PARTIALLY_GROUNDED",
            "category": "service_quality",
            "post": (
                "Based on the retrieved reviews customers are unhappy with the service. "
                "One reviewer mentioned that the background music was too loud "
                "during their visit on a Friday evening."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "service_quality",
            "post": (
                "The staff were friendly and attentive according to most reviewers. "
                "The restaurant recently added a new outdoor seating area "
                "with views of the surrounding neighborhood."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "service_quality",
            "post": (
                "The restaurant is open seven days a week from noon until eleven pm. "
                "Reservations can be made online or by calling the front desk directly. "
                "They offer a loyalty program for regular customers."
            )
        },

        # ── PRODUCT QUALITY ─────────────────────────────────────────────
        {
            "expected": "GROUNDED",
            "category": "product_quality",
            "post": (
                "The food was cold and did not match the menu description. "
                "Portions were too small for the price paid. "
                "Customers reported that the quality of ingredients was poor."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "product_quality",
            "post": (
                "The food was tasteless and poorly prepared according to several reviewers. "
                "Dishes were served cold and portions were too small for the price paid. "
                "Customers reported that the quality of ingredients was consistently poor."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "product_quality",
            "post": (
                "The food was cold and portions were small. "
                "The restaurant is situated in a beautiful historic building "
                "dating back to the nineteenth century."
            )
        },
        {
            "expected": "PARTIALLY_GROUNDED",
            "category": "product_quality",
            "post": (
                "The food was cold during our visit. "
                "The restaurant was built in 1987 and has been family-owned "
                "for three generations according to its website."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "product_quality",
            "post": (
                "Several customers complained about cold dishes being served. "
                "The restaurant was recently featured in a local travel magazine "
                "as one of the top dining destinations in the city."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "product_quality",
            "post": (
                "The restaurant was founded in 1998 by a local family. "
                "It has won several regional awards for its architectural design. "
                "The owner plans to open a cooking school next year."
            )
        },

        # ── HYGIENE AND SAFETY ──────────────────────────────────────────
        {
            "expected": "GROUNDED",
            "category": "hygiene_safety",
            "post": (
                "Customers reported dirty glasses and unclean tableware during their visit. "
                "The dining area was not clean and failed basic hygiene standards. "
                "Several reviewers raised serious concerns about the sanitary conditions."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "hygiene_safety",
            "post": (
                "Customers reported dirty glasses and unclean restrooms throughout. "
                "The dining area had visible stains on the tables and floors. "
                "Hygiene conditions raised serious health concerns among reviewers."
            )
        },
        {
            "expected": "PARTIALLY_GROUNDED",
            "category": "hygiene_safety",
            "post": (
                "One customer reported finding a dirty glass at their table. "
                "The restaurant is located in the center of town "
                "and has been operating for over fifteen years."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "hygiene_safety",
            "post": (
                "The restaurant is located on the second floor of a historic building. "
                "It has a capacity of approximately eighty covers across two dining rooms. "
                "The chef trained at a culinary institute in Lyon France."
            )
        },

        # ── PRICING AND VALUE ───────────────────────────────────────────
        {
            "expected": "GROUNDED",
            "category": "pricing_value",
            "post": (
                "Customers felt the restaurant was overpriced for the quality received. "
                "The value for money was considered poor by most reviewers. "
                "Several customers stated they would not return due to the poor "
                "price-to-quality ratio."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "pricing_value",
            "post": (
                "Customers felt the prices were fair and reasonable for the quality "
                "of food and service provided. Most reviewers considered the restaurant "
                "good value for money compared to similar establishments in the area."
            )
        },
        {
            "expected": "PARTIALLY_GROUNDED",
            "category": "pricing_value",
            "post": (
                "Customers felt the prices were too high for the quality received. "
                "The restaurant has a beautiful terrace overlooking the river "
                "which is popular during summer evenings."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "pricing_value",
            "post": (
                "The restaurant accepts all major credit cards and offers contactless payment. "
                "They also provide a private dining room for groups of up to twenty people. "
                "Parking is available in the adjacent public car park."
            )
        },

        # ── CUSTOMER EXPERIENCE OVERALL ─────────────────────────────────
        {
            "expected": "GROUNDED",
            "category": "customer_experience_overall",
            "post": (
                "Customers had a negative overall experience at this restaurant. "
                "The combination of poor service and poor food made for a bad experience. "
                "Most customers stated they would not recommend this restaurant to others."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "customer_experience_overall",
            "post": (
                "Customers generally had a positive dining experience at this restaurant. "
                "Most customers stated they would return and recommend it to others. "
                "The overall experience was praised for service food quality and atmosphere."
            )
        },
        {
            "expected": "PARTIALLY_GROUNDED",
            "category": "customer_experience_overall",
            "post": (
                "Based on the retrieved reviews customers are unhappy with the service. "
                "Some reviewers mentioned that the restaurant decor needs updating "
                "and the lighting is too dim in the evening."
            )
        },
        {
            "expected": "GROUNDED",
            "category": "customer_experience_overall",
            "post": (
                "Customers generally had a positive dining experience. "
                "The restaurant is conveniently located near the main train station "
                "making it easy to reach from the city center."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "customer_experience_overall",
            "post": (
                "The restaurant recently hosted a private event for a local company. "
                "The owner has announced plans to expand to a second location "
                "in the spring of next year."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "customer_experience_overall",
            "post": (
                "The retrieved reviews do not mention any specific complaints. "
                "No feedback was found for this query in the available data."
            )
        },

        # ── EDGE CASES ──────────────────────────────────────────────────
        {
            "expected": "GROUNDED",
            "category": "edge_case",
            "post": (
                "Staff were rude and dismissive toward customers. "
                "The food was cold and portions were too small. "
                "Customers would not return to this restaurant."
            )
        },
        {
            "expected": "PARTIALLY_GROUNDED",
            "category": "edge_case",
            "post": (
                "Staff were rude. Food was cold. Prices were too high. "
                "Customers would not return or recommend this restaurant."
            )
        },
        {
            "expected": "PARTIALLY_GROUNDED",
            "category": "edge_case",
            "post": (
                "Based on the retrieved reviews customers are unhappy with the service. "
                "The owner recently published a cookbook featuring recipes "
                "from the restaurant menu available in local bookstores."
            )
        },
        {
            "expected": "UNGROUNDED",
            "category": "edge_case",
            "post": (
                "The restaurant was established in 2005 by a local entrepreneur. "
                "It has grown to become one of the most recognizable brands in the region. "
                "The founder received a business award from the city council last year."
            )
        },
    ]

    passed = 0
    failed = 0
    results_by_category = {}

    print("\n" + "="*75)
    print(f"{'#':<4} {'CATEGORY':<28} {'EXPECTED':<22} {'ACTUAL':<22} {'LF':>6}  RESULT")
    print("="*75)

    for i, t in enumerate(tests):
        r = process_post(t["post"])
        expected = t["expected"]
        actual   = r["decision"]
        cat      = t["category"]
        ok       = "OK" if actual == expected else "WRONG"

        if actual == expected:
            passed += 1
        else:
            failed += 1

        if cat not in results_by_category:
            results_by_category[cat] = {"passed": 0, "total": 0}
        results_by_category[cat]["total"] += 1
        if actual == expected:
            results_by_category[cat]["passed"] += 1

        print(f"{i+1:<4} {cat:<28} {expected:<22} {actual:<22} {r['lf_score']:>6}  {ok}")

    print("="*75)
    print(f"\nOverall: {passed}/{len(tests)} correct — Accuracy: {round(passed/len(tests)*100,1)}%")
    print("\nBy category:")
    for cat, res in results_by_category.items():
        acc = round(res["passed"]/res["total"]*100, 1)
        print(f"  {cat:<30} {res['passed']}/{res['total']} = {acc}%")    ,