"""Hand-crafted seed dataset for Bhasha.

We don't depend on Groq/HF being available. This module produces ~600 high-quality
labeled customer-support samples across 7 categories x 3 languages.

For production, this is the *floor*. Use src.data.collector to add more
real/synthetic samples on top.
"""
from __future__ import annotations

import random
from typing import Iterator

CATEGORIES = [
    "order_tracking", "refund_request", "product_complaint",
    "delivery_issue", "payment_problem", "account_issue", "general_inquiry",
]
LANGUAGES = ["hindi", "english", "hinglish"]
SENTIMENTS = ["frustrated", "neutral", "polite", "angry", "confused"]


# ---------- Templates ----------
# Each template = list of (input, output, sentiment)
# We multiply by inserting variable slots ({{order_id}}, {{days}}, etc.)

ORDER_IDS = [
    "A12345", "B98712", "C45120", "D77321", "E61190", "F38201", "G91082",
    "H22045", "I63290", "J84711", "K01928", "L37265", "M50918", "N72341",
    "O93827", "P11904", "Q54382", "R68720", "S29104", "T80175", "U41673",
]
DAYS = ["2", "3", "4", "5", "6", "7", "8", "10", "12", "14"]
PRODUCTS_EN = [
    "mobile phone", "laptop", "headphones", "saree", "refrigerator", "tablet",
    "shoes", "smartwatch", "kurta", "washing machine", "TV", "kitchen mixer",
    "bedsheet set", "bluetooth speaker", "trimmer",
]
PRODUCTS_HI = [
    "mobile", "laptop", "headphones", "saree", "fridge", "tablet", "joote",
    "smartwatch", "kurta", "washing machine", "TV", "mixer", "bedsheet",
    "speaker", "trimmer",
]
AMOUNTS = ["499", "1,499", "2,999", "3,750", "5,499", "8,200", "12,999", "18,500", "24,990", "36,200"]
CITIES_HI = ["Delhi", "Mumbai", "Bengaluru", "Pune", "Patna", "Lucknow", "Jaipur"]


def _fill(s: str, **kwargs) -> str:
    return s.format(**kwargs)


# Hindi (Devanagari) templates
HI_ORDER_TRACKING = [
    ("मेरा order {od} को place हुआ था लेकिन {days} दिन से कुछ update नहीं है। कब आएगा?",
     "नमस्ते! आपकी परेशानी समझ आई। मैं अभी order ID {od} का status check कर रहा हूँ। एक minute का समय दीजिए, मैं आपको exact delivery date बताता हूँ।",
     "frustrated"),
    ("Order {od} का status क्या है?",
     "ज़रूर! Order ID {od} पर delivery 2 दिन में expected है। आप अपने registered mobile पर tracking SMS भी देख सकते हैं।",
     "neutral"),
    ("मेरा parcel अभी तक क्यों नहीं पहुँचा?",
     "इस असुविधा के लिए क्षमा करें। कृपया अपना order number बताइए, मैं courier partner से तुरंत update लेता हूँ।",
     "angry"),
    ("मेरा {prod} ऑर्डर {od} {city} में delivery के लिए कब आएगा?",
     "आपका order {od} {city} hub में पहुँच चुका है। आज शाम तक आपके address पर deliver हो जाएगा। Live tracking link SMS में भेज दिया है।",
     "neutral"),
    ("Order {od} dispatch तो हुआ है, but tracking update नहीं हो रहा।",
     "Tracking sometimes 12 घंटे की देरी से update होती है। मैंने courier से ताज़ा status लिया है — आपका parcel transit में है और कल शाम तक deliver expected है।",
     "frustrated"),
    ("कल वादा किया था आज तक मिल जाएगा, अब तक नहीं आया।",
     "बहुत खेद है। मैं आपके लिए तुरंत priority delivery लगाता हूँ और courier supervisor से बात कर रहा हूँ। आज रात 8 बजे तक आपके पास होगा, अन्यथा next day full refund।",
     "angry"),
    ("Order {od} cancel कर दिया है क्या?",
     "Order {od} active है, cancel नहीं हुआ। आप My Orders → Track में latest status देख सकते हैं। कुछ और मदद चाहिए?",
     "confused"),
]

HI_REFUND = [
    ("मुझे order {od} का refund चाहिए, product अच्छा नहीं है।",
     "बिल्कुल, मैं refund process शुरू करता हूँ। 5-7 working days में amount आपके original payment method पर वापस मिल जाएगा। एक confirmation SMS भी आएगा।",
     "neutral"),
    ("मैंने {days} दिन पहले return कराया था पर refund नहीं आया।",
     "देर के लिए माफ़ी चाहूँगा। मैं आपके refund request को escalate कर रहा हूँ। 48 घंटे में आपको बैंक से credit मिल जाएगी, अन्यथा मैं personally follow up करूँगा।",
     "frustrated"),
    ("Refund कितने दिन में आता है?",
     "Refund आमतौर पर 5-7 working days में original payment method पर credit होता है। UPI/Wallet में और तेज़ — 1-2 दिन में।",
     "neutral"),
    ("Order {od} पर ₹{amt} का refund कहाँ है?",
     "Order {od} पर ₹{amt} का refund {days} working days में credit होगा। मैं अभी bank reference share कर देता हूँ ताकि आप अपने bank से भी confirm कर सकें।",
     "frustrated"),
    ("Partial refund कैसे मिलेगा?",
     "Partial refund के लिए affected item की details share कीजिए। मैं admin से approval लेकर 24 घंटे में request process करवा दूँगा।",
     "polite"),
    ("Cash on delivery का refund कैसे होगा?",
     "COD orders का refund आपके bank account में NEFT से किया जाता है। कृपया account number और IFSC share कीजिए — secure form का link भेजता हूँ।",
     "confused"),
]

HI_PRODUCT = [
    ("मेरा {prod} काम नहीं कर रहा।",
     "इस परेशानी के लिए माफ़ी। कृपया मुझे बताइए — exactly क्या issue आ रहा है? मैं आपको troubleshooting करा सकता हूँ, और अगर ज़रूरत हो तो replacement भी।",
     "frustrated"),
    ("{prod} में dent है, खराब packing में आया।",
     "बहुत खेद है। हम आपको free replacement भेजेंगे। कृपया damaged item की 2-3 photos हमारे support email पर भेज दीजिए, मैं तुरंत pickup arrange करता हूँ।",
     "angry"),
    ("{prod} description से अलग है, fake लग रहा है।",
     "इस अनुभव के लिए हम वाकई sorry हैं। हम 100% authentic products बेचते हैं। कृपया photos share कीजिए — verification team review करेगी और full refund initiate करेंगे।",
     "angry"),
    ("Order {od} में गलत item आया है।",
     "बहुत असुविधा हुई। मैं तुरंत correct item dispatch करवाता हूँ और गलत item की free pickup arrange करता हूँ। 2-3 दिन में सही product आपके पास होगा।",
     "frustrated"),
    ("Warranty कैसे claim करें?",
     "Warranty claim के लिए My Orders → Order Details → Claim Warranty पर जाइए। Issue की description और 1-2 photos upload कीजिए। 48 घंटे में service partner से contact होगा।",
     "polite"),
    ("{prod} की quality बहुत कम है।",
     "Feedback के लिए धन्यवाद, और देरी के लिए माफ़ी। आप 7 दिन की no-questions-asked return policy use कर सकते हैं — क्या मैं abhi return arrange कर दूँ?",
     "frustrated"),
]

HI_DELIVERY = [
    ("Delivery boy address नहीं ढूँढ पा रहा।",
     "माफ़ी चाहूँगा। कृपया delivery executive से बात कराइए या उन्हें landmark और nearest pin बता दीजिए। मैं भी अपनी ओर से उन्हें address details forward कर देता हूँ।",
     "frustrated"),
    ("मेरी delivery slot क्या है आज?",
     "आज आपकी delivery 4 PM से 8 PM के बीच expected है। Delivery executive का number आपको SMS से मिल जाएगा।",
     "neutral"),
    ("Delivery address change कर सकते हैं?",
     "जी हाँ, dispatch से पहले address change हो सकता है। My Orders → Edit Address पर जाइए। अगर already shipped है, मुझे नया पता बताइए — courier से redirect request डाल देता हूँ।",
     "polite"),
    ("Mera order {city} में redirect हो सकता है क्या?",
     "बिल्कुल, मैं courier partner से redirection request raise कर रहा हूँ। {city} में redirect होने में 1 अतिरिक्त दिन लगेगा। Confirmation SMS से आ जाएगी।",
     "neutral"),
    ("मुझे evening के बाद delivery चाहिए।",
     "Evening time slot prefer करते हैं तो checkout पर 'Evening 6-9 PM' select कर सकते हैं। Existing order के लिए मैं courier को request note add कर देता हूँ।",
     "polite"),
    ("Two days से 'Out for Delivery' दिख रहा है, क्या हुआ?",
     "इसके लिए माफ़ी। यह आमतौर पर courier hub overload का result है। मैं अभी courier से status मांग रहा हूँ और आपको 2 घंटे में update देता हूँ।",
     "frustrated"),
]

HI_PAYMENT = [
    ("मेरे account से ₹{amt} कट गए लेकिन order place नहीं हुआ।",
     "घबराइए मत। यह temporary hold है, 5-7 working days में automatically refund हो जाएगा। अगर तब तक न आए, मुझे transaction reference share कीजिए — मैं manually trigger करवा दूँगा।",
     "frustrated"),
    ("Payment fail हो गयी, फिर भी पैसे कट गए।",
     "इस असुविधा के लिए क्षमा। यह failed transaction आमतौर पर 7 दिनों में reverse हो जाता है। मैं आपके लिए ticket raise कर रहा हूँ ताकि tracking आसान हो।",
     "angry"),
    ("UPI से payment कैसे करें?",
     "Checkout पर payment method में UPI select कीजिए, फिर अपनी UPI ID enter करें या QR scan करें। Payment instant confirm हो जाएगी।",
     "neutral"),
    ("EMI option कैसे enable करें?",
     "₹3,000 से ऊपर के orders पर No-Cost EMI available है। Credit card में checkout पर EMI tenure (3/6/9/12 months) select कर सकते हैं।",
     "polite"),
    ("Wallet balance refund नहीं हुआ।",
     "Wallet refund instant होते हैं। कृपया wallet section में 'Transaction History' check कीजिए। नहीं दिख रहा तो screenshot के साथ मुझे order ID भेजिए।",
     "confused"),
    ("Net banking transaction stuck है।",
     "Net banking transactions के लिए bank से 30 minutes तक का lag normal है। अगर deduction हुआ हो तो 7 दिनों में auto-reverse होगा।",
     "frustrated"),
]

HI_ACCOUNT = [
    ("मेरा account login नहीं हो रहा।",
     "एक minute में solve कर देते हैं। कृपया password reset link पर click कीजिए जो मैं आपके registered email पर भेज रहा हूँ। नया password set करते ही login हो जाएगा।",
     "confused"),
    ("Mobile number कैसे update करें?",
     "Profile → Settings → Personal Details पर जाइए, वहाँ 'Edit Mobile' option मिलेगा। OTP verify करने पर number update हो जाएगा।",
     "neutral"),
    ("Account delete करना है, कैसे करूँ?",
     "Profile → Settings → Privacy → Delete Account पर जाइए। Request submit करने पर 7 दिनों में account permanently deleted हो जाएगा।",
     "neutral"),
    ("Email बदलना है पर OTP नहीं आ रहा।",
     "Spam folder में check कीजिए, कई बार वहाँ चला जाता है। नहीं मिला तो 'Resend OTP' पर click कीजिए — 30 seconds बाद वो enable हो जाता है।",
     "frustrated"),
    ("दो account merge हो सकते हैं?",
     "Yes, हम दो accounts merge कर सकते हैं। दोनों accounts के registered email मुझे share कीजिए, मैं security verification के बाद merge process शुरू करता हूँ।",
     "polite"),
    ("Address book से purana address remove कैसे करूँ?",
     "My Account → Saved Addresses पर जाइए, address के नीचे 'Delete' option पर click कीजिए। Removal instant होती है।",
     "confused"),
]

HI_GENERAL = [
    ("क्या आप EMI option offer करते हैं?",
     "जी हाँ! ₹3,000 से ऊपर के orders पर 3, 6, 9 और 12 महीनों की No-Cost EMI available है। Checkout पर payment method में select कर सकते हैं।",
     "neutral"),
    ("क्या weekend पर delivery होती है?",
     "बिल्कुल, हम Sunday सहित सभी 7 दिन delivery करते हैं। कुछ remote pin codes में Sunday off हो सकता है।",
     "polite"),
    ("Bulk order का discount मिलेगा?",
     "Bulk orders के लिए हमारी Business team से बात कीजिए। 10+ items पर 5-15% तक discount possible है। मैं link DM कर रहा हूँ।",
     "polite"),
    ("क्या आप GST invoice देते हैं?",
     "हाँ, हम सभी orders के साथ GST invoice provide करते हैं। Order page पर 'Add GSTIN' option में आप अपना GST number डाल सकते हैं।",
     "neutral"),
    ("Customer support के घंटे क्या हैं?",
     "हमारा support 7 दिन, सुबह 9 बजे से रात 9 बजे तक उपलब्ध है। 24/7 chatbot भी available है urgent issues के लिए।",
     "polite"),
    ("Loyalty program कैसे join करें?",
     "Sign up करते ही आप Bronze tier पर automatically join हो जाते हैं। हर purchase पर points मिलते हैं — Profile → Loyalty में details देखिए।",
     "neutral"),
    ("Gift card use कैसे करें?",
     "Checkout पर 'Apply Gift Card' option में 16-digit code डालिए। Balance instantly apply हो जाएगा।",
     "polite"),
]

# English templates
EN_ORDER_TRACKING = [
    ("Order {od} has been pending for {days} days. Any update?",
     "Apologies for the wait. I'm pulling up order {od} now — it's currently with our delivery partner and expected within 2 working days. I'll share the tracking link with you over SMS.",
     "frustrated"),
    ("Where is my order {od}?",
     "Order {od} has been dispatched and is in transit. Estimated delivery is by tomorrow evening. You can track live progress via the SMS link sent to your registered number.",
     "neutral"),
    ("Can you confirm if my order has shipped?",
     "Yes, your order has been shipped. The courier partner will reach you in 24-48 hours. I'll DM the AWB number now.",
     "polite"),
    ("Why is my {prod} order ({od}) stuck in transit for {days} days?",
     "I'm sorry for the delay. Long transit usually means a courier hub overload. I've just escalated to the courier partner — you'll get a precise ETA within 2 hours, and we'll prioritize delivery.",
     "frustrated"),
    ("My order shows 'Out for Delivery' since yesterday.",
     "That shouldn't happen. I'm contacting the delivery executive directly to confirm. Could you share your pin code? I'll get back within 30 minutes with a real ETA.",
     "angry"),
    ("Can you give me the AWB number for {od}?",
     "Sure! AWB for order {od} will be in the SMS we sent at dispatch. If you can't find it, I can DM it now — please confirm your registered phone number.",
     "neutral"),
    ("Did my order get cancelled?",
     "Order {od} is still active and on track to deliver. Cancellations always trigger an SMS + email — if you didn't receive one, you're good.",
     "confused"),
]

EN_REFUND = [
    ("I want a refund for order {od}.",
     "Sure, I'll initiate the refund right away. The amount will reflect in your original payment method within 5-7 working days. You'll get an email confirmation shortly.",
     "neutral"),
    ("My refund of ₹{amt} hasn't been credited even after {days} days.",
     "I'm sorry for the delay. Let me escalate this and check the bank reference for ₹{amt}. I'll get back to you within 24 hours with the resolution and a manual push if needed.",
     "frustrated"),
    ("How long does a refund take?",
     "Refunds are typically credited within 5-7 working days for cards/NEFT, 1-2 days for UPI/wallets. You'll receive an SMS once the bank confirms.",
     "neutral"),
    ("Can I get a partial refund for damaged accessory?",
     "Absolutely. Share 1-2 photos of the damage on our support email. We'll process a partial refund within 48 hours after verification.",
     "polite"),
    ("Refund for COD order — how does it work?",
     "For COD orders, refunds are issued via NEFT to your bank account. We'll need your account number and IFSC — I'll send a secure form link.",
     "confused"),
    ("I returned the item but no refund yet.",
     "Refunds typically start once the warehouse confirms the return. I'm checking the status of your return now — I'll update you within 4 hours.",
     "frustrated"),
]

EN_PRODUCT = [
    ("The {prod} I received is defective.",
     "I'm really sorry to hear that. Please share 2-3 photos of the defect on our support email and I'll arrange a free pickup and replacement immediately.",
     "angry"),
    ("Product quality is poor, not as described.",
     "Thank you for the feedback, and I apologize. You're eligible for a no-questions-asked return within 7 days. Shall I initiate a return pickup?",
     "frustrated"),
    ("My {prod} stopped working after {days} days.",
     "Sorry about that. {prod} comes with a manufacturer warranty — I'll register a service request now. You'll be contacted by the service partner within 48 hours.",
     "frustrated"),
    ("Wrong item delivered in order {od}.",
     "Apologies for the mix-up. I'll dispatch the correct item today and arrange a free pickup of the wrong one. ETA for the correct item: 2-3 days.",
     "angry"),
    ("How do I claim warranty for my {prod}?",
     "Go to My Orders → Order Details → Claim Warranty. Upload a brief description and 1-2 photos. A service partner will reach you within 48 hours.",
     "polite"),
    ("The packaging was sealed but item inside is missing.",
     "That's unacceptable, and I'm sorry. I'm raising this with the warehouse for investigation and ordering you a replacement at no charge. ETA: 3 working days.",
     "angry"),
]

EN_DELIVERY = [
    ("Delivery hasn't reached my address yet.",
     "Apologies for the delay. Could you confirm the order ID? I'll contact the delivery partner and get a precise ETA back to you.",
     "frustrated"),
    ("Can I change my delivery address?",
     "Yes, you can change the address before the order is dispatched. Go to My Orders → Edit Address. If it's already shipped, I can request the courier to redirect — share the new address please.",
     "neutral"),
    ("The delivery partner couldn't find my house.",
     "Sorry for the trouble. Please share a landmark and I'll forward it to the courier. Alternately, ask them to call you 5 minutes before reaching — they'll wait.",
     "frustrated"),
    ("Can I get evening delivery only?",
     "Yes — at checkout you can pick the 6 PM-9 PM slot. For your existing order, I'll add a request note for the courier.",
     "polite"),
    ("My delivery has been delayed twice.",
     "I completely understand the frustration. Let me check why this is happening and get back within an hour. As goodwill, I'll also add a small credit to your wallet.",
     "angry"),
    ("Can I redirect my parcel to {city}?",
     "Yes, redirection to {city} is possible. I'll request the courier — there'll be 1 extra day in transit. Please confirm the new full address.",
     "neutral"),
]

EN_PAYMENT = [
    ("My payment of ₹{amt} got deducted but the order failed.",
     "I understand your concern. This is a hold which will auto-reverse in 5-7 working days. If it doesn't, share the transaction reference and I'll raise a chargeback request manually.",
     "frustrated"),
    ("Can I pay through UPI?",
     "Yes, we accept UPI, debit/credit cards, net banking, wallets, and cash on delivery. UPI is the fastest and gets instant confirmation.",
     "polite"),
    ("EMI option — how do I check eligibility?",
     "On orders above ₹3,000 with eligible cards, the EMI option appears at checkout. You can pick 3, 6, 9, or 12-month tenures. No paperwork required.",
     "neutral"),
    ("My net banking transaction is stuck.",
     "Net banking can have a 30-minute lag with the bank. If money was debited, it auto-reverses within 7 days. Share the reference number and I'll track it.",
     "frustrated"),
    ("Wallet refund of ₹{amt} not credited.",
     "Wallet refunds are usually instant. Please check the wallet transaction history. If still missing, send a screenshot — I'll escalate immediately.",
     "confused"),
    ("Is COD available for my pin code?",
     "COD availability is shown at checkout based on your pin code. If it's not visible, your area may be temporarily out of COD coverage.",
     "polite"),
]

EN_ACCOUNT = [
    ("I forgot my password.",
     "No worries. Click 'Forgot Password' on the login page, enter your registered email, and we'll send a reset link. The link is valid for 30 minutes.",
     "confused"),
    ("How do I delete my account?",
     "I'm sorry to see you go. You can request account deletion from Settings → Privacy → Delete Account. We'll process it within 7 days as per our policy.",
     "neutral"),
    ("My account is locked after multiple wrong attempts.",
     "For security, we lock accounts after 5 wrong attempts. You can unlock immediately via 'Forgot Password' which resets and unlocks at once.",
     "frustrated"),
    ("How do I update my email address?",
     "Profile → Settings → Personal Details → Edit Email. We'll send an OTP to the new email — verify and you're done.",
     "neutral"),
    ("OTP isn't reaching me.",
     "Please check your spam folder, and ensure 'Do Not Disturb' isn't blocking SMS. If still missing, try again after 30 seconds — there's a built-in cooldown.",
     "frustrated"),
    ("Can I merge two accounts?",
     "Yes — share both registered emails. After security verification, we can merge them. Order history, addresses, and wallet balance are preserved.",
     "polite"),
]

EN_GENERAL = [
    ("Do you ship internationally?",
     "Currently we ship within India only. We're working on expanding to UAE and Singapore soon.",
     "neutral"),
    ("What are your customer support hours?",
     "Our support is available 7 days a week, 9 AM to 9 PM IST. For urgent issues, the chatbot is available 24/7.",
     "polite"),
    ("Do you give GST invoice?",
     "Yes, GST invoices are issued for every order. Add your GSTIN on the order page before payment to get a B2B invoice.",
     "neutral"),
    ("How does your loyalty program work?",
     "You're auto-enrolled in Bronze tier on signup. Each purchase earns points; reach Silver/Gold for free shipping, early sales, and exclusive offers.",
     "polite"),
    ("Bulk order discounts?",
     "Bulk orders (10+ items) qualify for 5-15% discount via our Business team. I'll DM the contact link.",
     "polite"),
    ("How do I redeem a gift card?",
     "At checkout, click 'Apply Gift Card' and enter the 16-digit code. The balance applies instantly to your order total.",
     "neutral"),
    ("Do you do same-day delivery?",
     "Same-day delivery is available in Bengaluru, Mumbai, Delhi, and Hyderabad for select pin codes if you order before 12 PM. Look for the badge on the product page.",
     "polite"),
]

# Hinglish (mixed) templates
HG_ORDER_TRACKING = [
    ("Bhai mera order {od} {days} din se pending hai. Kab aayega?",
     "Bhai, sorry for the wait! Order {od} dispatch ho chuka hai aur 2 din mein deliver ho jayega. Tracking link main abhi SMS karta hoon.",
     "frustrated"),
    ("Order kab aayega yaar?",
     "Order ID share kar do, main exact ETA bata deta hoon. Mostly 2-3 din mein aa jaata hai.",
     "neutral"),
    ("Order {od} ka status batao please.",
     "Sure! Order {od} abhi 'Out for Delivery' status mein hai. Aaj shaam tak deliver ho jayega.",
     "polite"),
    ("Mera {prod} kab tak deliver hoga {city} mein?",
     "{city} ke liye {prod} ki standard delivery 3-4 din lagti hai. Order {od} aaj dispatch hua hai, so by next 2 days reach ho jayega.",
     "neutral"),
    ("Tracking page pe kuch nahi dikh raha.",
     "Tracking sometimes 12 ghante late update hoti hai. Maine courier se latest pulled hai — parcel transit mein hai aur kal shaam tak deliver expected.",
     "frustrated"),
    ("Promised date nikal gayi, ab kab milega?",
     "Bahut sorry. Main priority delivery flag laga raha hoon aur courier supervisor se baat kar raha hoon. Aaj raat 8 baje tak ya full refund.",
     "angry"),
    ("Order cancel ho gaya kya {od}?",
     "Nahi bhai, order {od} active hai. Cancel hone par hum SMS + email bhejte hain. My Orders mein latest status dekh sakte ho.",
     "confused"),
]

HG_REFUND = [
    ("Refund chahiye order {od} ka. Product theek nahi hai.",
     "Bilkul, main abhi refund initiate karta hoon. 5-7 working days mein original payment method pe amount aa jayega.",
     "neutral"),
    ("Yaar {days} din ho gaye, refund kab aayega?",
     "Sorry for the delay. Main isse escalate kar raha hoon — 24 ghante mein update milega aur agar zaroorat padi to manual push bhi karwa dunga.",
     "frustrated"),
    ("Refund kitne din mein aata hai?",
     "Card/NEFT refunds 5-7 working days mein aate hain. UPI/Wallet ek-do din mein. Confirmation SMS bhi milegi.",
     "neutral"),
    ("Order {od} ka ₹{amt} refund kahaan hai?",
     "Order {od} pe ₹{amt} ka refund {days} working days mein credit hoga. Bank reference share kar deta hoon — apne bank se bhi confirm kar lena.",
     "frustrated"),
    ("Partial refund possible hai kya?",
     "Haan, affected item ki photos share karo. Admin approval ke baad 24 ghante mein partial refund process kar dunga.",
     "polite"),
    ("COD order ka refund kaise milega?",
     "COD orders ka refund NEFT se bank account mein hota hai. Account number aur IFSC chahiye — secure form ka link DM karta hoon.",
     "confused"),
]

HG_PRODUCT = [
    ("{prod} damaged aaya hai.",
     "Bahut sorry. Photos support email pe bhej do, main free replacement aur pickup turant arrange karta hoon.",
     "angry"),
    ("Product working theek se nahi kar raha.",
     "Maafi chahta hoon. Quick troubleshoot kar lete hain, agar resolve nahi hua to free replacement de denge.",
     "frustrated"),
    ("Order {od} mein wrong item aaya hai.",
     "Bahut asuvidha hui. Main correct item aaj dispatch karwa raha hoon aur galat item ki free pickup arrange kar raha hoon. 2-3 din mein sahi product aapke paas hoga.",
     "frustrated"),
    ("{prod} nakli lag raha hai bhai.",
     "Hum 100% authentic products bechte hain. Photos share kar do — verification team review karegi aur agar issue confirm hua to full refund initiate hoga.",
     "angry"),
    ("Warranty kaise claim karu apne {prod} ki?",
     "My Orders → Order Details → Claim Warranty pe jao. Issue description aur 1-2 photos upload karo. 48 ghante mein service partner contact karega.",
     "polite"),
    ("Sealed packing thi par item missing tha.",
     "Yeh bilkul acceptable nahi hai. Warehouse investigation raise kar raha hoon aur free replacement bhi dispatch kar raha hoon. ETA: 3 din.",
     "angry"),
]

HG_DELIVERY = [
    ("Delivery boy address nahi dhoondh paa raha.",
     "Sorry for the trouble. Aap unhe landmark bata do ya call par guide karo — main bhi apni taraf se address forward kar deta hoon.",
     "frustrated"),
    ("Slot kya hai aaj delivery ka?",
     "Aaj 4 PM se 8 PM ke beech delivery expected hai. Delivery partner ka number SMS mein milega.",
     "neutral"),
    ("Address change kar sakte hain delivery se pehle?",
     "Haan bhai, dispatch se pehle My Orders → Edit Address mein change kar sakte ho. Already shipped hai to courier ko redirect request bhej deta hoon — naya address share karo.",
     "polite"),
    ("Mera order {city} mein redirect ho jayega kya?",
     "Bilkul, courier partner se redirection raise kar raha hoon. {city} ke liye 1 extra din lagega. Confirmation SMS aa jayegi.",
     "neutral"),
    ("Mujhe evening slot chahiye sirf.",
     "Evening slot (6-9 PM) checkout pe select kar sakte ho. Existing order ke liye main courier ko request note add kar deta hoon.",
     "polite"),
    ("2 din se 'Out for Delivery' dikha raha hai bhai.",
     "Iske liye sorry. Yeh aksar courier hub overload ka result hai. Main abhi courier se status le raha hoon, 2 ghante mein update doonga.",
     "frustrated"),
]

HG_PAYMENT = [
    ("Payment fail hui par paise ₹{amt} cut gaye.",
     "Tension mat lo. Yeh hold hai, 5-7 working days mein auto-reverse ho jayega. Agar nahi hua to transaction ID share karna, main manually solve karwa dunga.",
     "frustrated"),
    ("UPI se pay kar sakte hain?",
     "Haan bilkul, UPI accept karte hain. Sabse fast option hai, instant confirmation milti hai.",
     "polite"),
    ("EMI eligibility kaise check karu?",
     "₹3,000+ orders pe eligible cards ke saath checkout pe EMI option dikhta hai. 3/6/9/12 month tenure pick kar sakte ho — koi paperwork nahi.",
     "neutral"),
    ("Net banking transaction stuck hai.",
     "Net banking mein 30 minutes ka bank lag normal hai. Paise debit hue to 7 din mein auto-reverse honge. Reference number share karo, main track kar deta hoon.",
     "frustrated"),
    ("Wallet ka ₹{amt} refund nahi aaya.",
     "Wallet refund instant hote hain. Wallet → Transaction History check karo. Nahi mil raha to screenshot bhejo, main escalate kar deta hoon.",
     "confused"),
    ("COD available hai mere pin code mein?",
     "COD availability checkout pe pin code ke basis pe dikhti hai. Agar nahi dikh raha, your area temporarily out of COD coverage ho sakta hai.",
     "polite"),
]

HG_ACCOUNT = [
    ("Login nahi ho raha account mein.",
     "1 minute mein solve karte hain. 'Forgot Password' pe click karo, reset link email pe milega — naya password set karte hi login ho jayega.",
     "confused"),
    ("Mobile number update karna hai.",
     "Profile → Settings → Personal Details mein 'Edit Mobile' option hai. OTP verify karte hi number update ho jayega.",
     "neutral"),
    ("Account locked ho gaya wrong password attempts ke baad.",
     "Security ke liye 5 wrong attempts ke baad account lock hota hai. 'Forgot Password' use karo — reset hote hi unlock bhi ho jayega.",
     "frustrated"),
    ("Email change karna hai kaise?",
     "Profile → Settings → Personal Details → Edit Email pe jao. Naye email pe OTP verify karte hi update ho jayega.",
     "neutral"),
    ("OTP nahi aa raha bhai.",
     "Spam folder check karo, kabhi kabhi waha jaata hai. Nahi aaya to 30 seconds baad 'Resend OTP' enable hota hai — try karo.",
     "frustrated"),
    ("Do account merge ho sakte hain?",
     "Haan, dono accounts ke registered email share karo. Security verification ke baad merge process karunga — orders, addresses, wallet sab preserve rahega.",
     "polite"),
]

HG_GENERAL = [
    ("EMI option hai kya?",
     "Haan! ₹3,000+ ke orders pe 3/6/9/12 mahine ki No-Cost EMI available hai. Checkout pe select kar sakte ho.",
     "neutral"),
    ("Weekend pe delivery hoti hai?",
     "Haan, Sunday samet saare 7 din delivery karte hain. Kuch remote pin codes pe Sunday off ho sakta hai.",
     "polite"),
    ("GST invoice milta hai?",
     "Haan, har order ke saath GST invoice issue karte hain. Order page pe 'Add GSTIN' option mein number daalna B2B invoice ke liye.",
     "neutral"),
    ("Loyalty program kaise kaam karta hai?",
     "Sign up pe Bronze tier mein auto-enrolled ho jaate ho. Har purchase pe points milte hain — Silver/Gold pe free shipping aur exclusive offers.",
     "polite"),
    ("Bulk order discount milega kya?",
     "10+ items ke liye Business team se baat karo, 5-15% tak discount milta hai. Link DM kar raha hoon.",
     "polite"),
    ("Gift card kaise use karu?",
     "Checkout pe 'Apply Gift Card' option mein 16-digit code daalo. Balance instant apply ho jayega order total mein.",
     "neutral"),
    ("Customer support ke timing kya hain?",
     "9 AM se 9 PM, hafte ke 7 din. Urgent issues ke liye 24/7 chatbot bhi available hai.",
     "polite"),
]


CATEGORY_TEMPLATES: dict[str, dict[str, list[tuple[str, str, str]]]] = {
    "order_tracking": {"hindi": HI_ORDER_TRACKING, "english": EN_ORDER_TRACKING, "hinglish": HG_ORDER_TRACKING},
    "refund_request": {"hindi": HI_REFUND,         "english": EN_REFUND,         "hinglish": HG_REFUND},
    "product_complaint": {"hindi": HI_PRODUCT,     "english": EN_PRODUCT,        "hinglish": HG_PRODUCT},
    "delivery_issue": {"hindi": HI_DELIVERY,       "english": EN_DELIVERY,       "hinglish": HG_DELIVERY},
    "payment_problem": {"hindi": HI_PAYMENT,       "english": EN_PAYMENT,        "hinglish": HG_PAYMENT},
    "account_issue": {"hindi": HI_ACCOUNT,         "english": EN_ACCOUNT,        "hinglish": HG_ACCOUNT},
    "general_inquiry": {"hindi": HI_GENERAL,       "english": EN_GENERAL,        "hinglish": HG_GENERAL},
}


def _slot_values(lang: str, rng: random.Random) -> dict:
    return {
        "od": rng.choice(ORDER_IDS),
        "days": rng.choice(DAYS),
        "amt": rng.choice(AMOUNTS),
        "prod": rng.choice(PRODUCTS_HI if lang == "hindi" else PRODUCTS_EN),
        "city": rng.choice(CITIES_HI),
    }


def generate_seed(samples_per_combo: int = 30, seed: int = 42) -> Iterator[dict]:
    """Yields ~30 * 7 * 3 = 630 samples by default.

    Uses templates with random slot values to give variety while keeping
    every output high-quality and human-authored at the *template* level.
    """
    rng = random.Random(seed)
    for cat, lang_map in CATEGORY_TEMPLATES.items():
        for lang, templates in lang_map.items():
            for i in range(samples_per_combo):
                inp_t, out_t, sent = templates[i % len(templates)]
                slots = _slot_values(lang, rng)
                inp = _safe_format(inp_t, slots)
                out = _safe_format(out_t, slots)
                yield {
                    "input": inp,
                    "output": out,
                    "language": lang,
                    "category": cat,
                    "sentiment": sent,
                }


def _safe_format(template: str, slots: dict) -> str:
    try:
        return template.format(**slots)
    except (KeyError, IndexError):
        return template


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    out = sys.argv[1] if len(sys.argv) > 1 else "data/raw/seed.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for s in generate_seed():
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} seed samples to {out}")
