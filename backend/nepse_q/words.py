"""The words NEPSE-Q knows, and nothing else: no question is read and no record is opened here.

To teach it a word, find the table the word belongs to:

    SECTORS     "hydros" -> Hydropower
    FIGURES     "price to earnings" -> pe
    TOPICS      "book close" -> dividend
    NOT_HELD    things people ask about that this computer has no record of
    MEANINGS    "What is P/E?" in one or two plain sentences
    GLOSS       Nepali words, in Roman letters and in Nepali script -> English
    COMPANIES   "Nabil Bank" -> NABIL
    FILLER      words that change nothing ("please", "the", "ko")

Every pattern is a regular expression, matched without regard to capitals. A word that is in none of
these tables is not ignored: the question is then not answered, and the word is named to the person.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from collections.abc import Iterable


def word(pattern: str) -> re.Pattern[str]:
    """A pattern that has to stand as whole words."""
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.I)


# ── sectors ──────────────────────────────────────────────────────────────────
#: longer names first: "development bank" is no commercial bank, "non-life" is no life insurer
SECTORS: list[tuple[re.Pattern[str], str]] = [
    (word(p), name)
    for p, name in (
        (r"development banks?|dev banks?|bikas banks?", "Development Banks"),
        (r"micro ?-?finances?(?: compan(?:y|ies))?|laghu ?bitt?a", "Microfinance"),
        (r"non ?-?life(?: insurance| insurers?)?(?: compan(?:y|ies))?|general insurance", "Non-Life Insurance"),
        (r"life insurance(?: compan(?:y|ies))?|life insurers?", "Life Insurance"),
        (r"hydro ?-?powers?(?: compan(?:y|ies))?|hydros?(?: compan(?:y|ies))?", "Hydropower"),
        (r"mutual funds?", "Mutual Fund"),
        (r"hotels?(?: (?:and|&) tourism)?|tourism", "Hotels & Tourism"),
        (r"manufactur(?:ing|ers?)(?: (?:and|&) processing)?(?: compan(?:y|ies))?", "Manufacturing & Processing"),
        (r"investment (?:compan(?:y|ies)|sector|stocks?|shares?)", "Investment"),
        (r"trading (?:compan(?:y|ies)|sector|stocks?|shares?)", "Trading"),
        (r"finance (?:compan(?:y|ies)|sector|stocks?|shares?)|finances", "Finance"),
        (r"commercial banks?|banks?|banking", "Commercial Banks"),
    )
]

# ── figures ──────────────────────────────────────────────────────────────────
#: a figure of a company -> the words for it. records.FIGURES says where each one comes from.
FIGURES: list[tuple[re.Pattern[str], str]] = [
    (word(p), name)
    for p, name in (
        (
            r"p ?/ ?e(?: ratios?)?|pe(?: ratios?)?|price[- ]to[- ]earnings?(?: ratios?)?|expensive|cheap(?:er|est)?|(?:over|under)valued|valuation|costl(?:y|iest)|dearest",
            "pe",
        ),
        (r"p ?/ ?b ?v?(?: ratios?)?|pbv?(?: ratios?)?|price[- ]to[- ]book(?: ratios?)?", "pb"),
        (r"book ?values?|net ?worth|bvps", "book_value"),
        (
            r"dividend yields?|yields?|(?:highest|higher|lowest|lower|most|more|biggest|bigger|best|better|least) (?:cash )?dividends?|dividend (?:most|highest)",
            "dividend_yield",
        ),
        (
            r"market ?cap(?:itali[sz]ation)?s?|market values?|(?:biggest|largest|smallest)(?= (?:\w+ )?(?:compan|stock|share|bank|hydro|insur|finance|micro|life|non|hotel|develop|commercial|manufact)|\W*$)|how big|bigger|worth of the company",
            "market_cap",
        ),
        (r"returns? on equity|roe", "roe"),
        (r"eps|earnings? (?:per|a) share", "eps"),
        (r"turnovers?|most (?:traded|active)|(?:money|value) traded", "turnover"),
        (r"volumes?|(?:number of )?shares traded|how many shares(?: of)?\s+(?:were |was |are |got )?traded", "volume"),
    )
]

# ── what is asked ────────────────────────────────────────────────────────────
#: tried from the top, and what one pattern has read the next ones do not see again
TOPICS: list[tuple[str, re.Pattern[str]]] = [
    (name, word(p))
    for name, p in (
        ("bonus", r"bonus(?: shares?)?"),
        ("book_close", r"book ?clos(?:e|es|ed|ure|ing)(?: dates?)?|books? closes?"),
        ("rights", r"rights? shares?|rights(?: issue)?"),
        ("dividend", r"(?:cash )?dividends?"),
        ("loss", r"(?:net )?loss(?:es)?|loss[- ]making"),
        (
            "profit",
            r"(?:net )?profits?|profitable|earn(?:s|ed|ings?)?|results?|net income|quarterly(?: reports?)?|reports?",
        ),
        ("quarter", r"quarters?"),
        (
            "high_low",
            r"52[- ]?weeks? (?:highs?|lows?)|(?:year'?s?|yearly) (?:highs?|lows?)|all[- ]time (?:highs?|lows?)|(?:highest|lowest|maximum|minimum|top|peak|record) (?:ever )?(?:price|level|point|close|high|low)|peak|how (?:high|low)|high(?:est)?(?: and | or | ?/ ?| )(?:the )?low(?:est)?|(?:highest|lowest)(?= of\b|\W*$)|(?:its |the )?(?:highs?|lows?)(?= (?:of|for|in|on|over|this|last)\b|\W*$)",
        ),
        ("compare", r"compar(?:e|ed|ing|ison)(?: (?:to|with))?|versus|vs\.?|against|than|difference|better or"),
        ("unusual", r"unusual(?:ly)?|abnormal|busy|busier|busiest|strange|spikes?|surges?"),
        (
            "how",
            r"doing|going|tell me about|about|status|overview|details?|info(?:rmation)?|summary|perform(?:s|ing)?|performance|look(?:s|ing)?(?= \W*$)",
        ),
        (
            "rose",
            r"r[io]se|rises|risen|rising|gain(?:s|ed|ers?|ing)?|went up|gone? up|goes up|up|climb(?:ed|s)?|jumped|increased?|winners?|advanced",
        ),
        (
            "fell",
            r"f[ae]ll|falls|fallen|falling|went down|gone? down|goes down|down|drop(?:s|ped)?|lost|los(?:e|es|ing|ers?)|declined?|decreased?|slipped|crash(?:ed)?",
        ),
        ("moved", r"mov(?:e|ed|es)|chang(?:e|ed|es)|performed|returns?|returned|did|do|done|been|fared?|trend(?:ed)?"),
        ("price", r"prices?|trading at|traded at|clos(?:e|ed|ing)|ltp|quotes?|rates?|worth|costs?|share value"),
    )
]

#: "highest", "best" and the like say which end is meant
HIGH = word(
    r"best|better|most|top|biggest|bigger|largest|larger|highest|higher|high|maximum|max|more|greatest|strongest|dearest|expensive"
)
LOW = word(r"worst|worse|least|lowest|lower|low|minimum|min|less|smallest|smaller|weakest|cheap(?:er|est)?|undervalued")

MINE = word(r"my|mine|i|me|we|our")
#: the paper book: "do I own", "my portfolio"
HOLD = word(
    r"own(?:ed)?|hold(?:ing|ings)?|portfolio|positions?|bought|buy|sold|sell|invest(?:ed|ments?)?|average (?:cost|price)|wacc|paper"
)
WATCHLIST = word(r"watch ?lists?|follow(?:ing|ed)?")
BOUGHT, SOLD = word(r"buy|bought|purchases?"), word(r"sell|sold|sales?")
TRADES = word(
    r"trades?|transactions?|purchases?|sales?|(?:did i|i) (?:last )?(?:buy|bought|sell|sold)|(?:buy|bought|sell|sold) last"
)
#: "it", "that company": the one the talk is about
POINTS = word(
    r"it|its|it's|this (?:one|company|share|stock)|that(?: (?:one|company|share|stock))?|these|those|they|them|their|the (?:company|share|stock|two)|tyo|tyasko|tesko|yesko|yasko|yo"
)
#: "and NTC?", "what about last month?" go on from the question before
GOES_ON = re.compile(r"^\W*(?:and|ani|also|then|so|ok(?:ay)?|what about|how about|only|just|or|ra|instead)\b", re.I)
WHICH = word(r"which|what|kun|who|list|show|top|companies|company|stocks?|shares|scrips?|sectors?")
MARKET = word(r"nepse(?: index)?|the (?:index|market)|index|share ?market|stock ?market|market")

# ── what is not on record, not known, or not ours to say ─────────────────────
#: the words -> what to call it when saying that there is no record of it
NOT_HELD: list[tuple[re.Pattern[str], str]] = [
    (word(p), name)
    for p, name in (
        (r"news|headlines?|announcements?|notices?", "news"),
        (r"why|reasons?|causes?|caused", "the reasons behind a move"),
        (r"brokers?|floor ?sheets?|who (?:is|are|was|were)? ?(?:buying|selling|bought|sold)", "who bought and sold"),
        (
            r"gold|silver|dollars?|usd|exchange rates?|petrol|diesel|crude|vegetables?",
            "the prices of gold, currencies or goods",
        ),
        (r"inflation|remittances?|interest rates?|bank rate|policy rate|gdp|economy|reserves", "the economy"),
        (r"ipos?|fpos?|new issues?|allotments?", "new share issues"),
        (
            r"holidays?|market hours|(?:market|nepse) (?:is )?open(?! at)|is (?:the )?(?:market|nepse) closed|open today|closed today|closed tomorrow",
            "holidays",
        ),
        (
            r"rsi|macd|bollinger(?: bands?)?|super ?trend|(?:\d+ ?-?days? )?moving averages?|[se]ma|support|resistance|overbought|oversold|signals?|charts?",
            "chart signals",
        ),
        (r"alerts?|remind(?: me)?|notify(?: me)?|warn me", "alerts"),
        (r"tax(?:es)?|fees?|commissions?|brokerage", "taxes and fees"),
        (r"risk(?:y|ier|iest)?|volatil(?:e|ity)|beta|safe(?:r|st)?", "a measure of risk"),
        (r"promoters?|ceo|chair(?:man|person)|directors?|employees|owners?", "the people behind a company"),
        (r"agm|annual general meeting|mergers?|merg(?:e|ed|ing)", "meetings and mergers"),
        (
            r"market shares?|revenues?|margins?|assets|deposits|loans|npl|debt|liabilities|paid ?-?up(?: capital)?",
            "that line of the accounts",
        ),
    )
]

_WILL = r"(?:reach|hit|touch|cross|rise|fall|drop|climb|recover|crash|double|go (?:up|down|over|above|below|to)|get to|be (?:at|above|below|worth|up|down)|bounce|grow|increase|decrease|close|do|perform|happen)"
FUTURE = re.compile(
    rf"\b(?:will|would|can|could|might|may|shall)\b(?: \w+){{0,4}}? {_WILL}\b|\b(?:going to|gonna|likely to|expected to|about to) {_WILL}\b|\b(?:price target|target price|target|forecast|predict\w*|prediction|future|outlook)\b|"
    r"\b(?:tomorrow|next (?:day|week|month|year)|bholi|parsi|aune (?:hapta|mahina|barsa)|arko (?:hapta|mahina|barsa))\b|"
    r"\b(?:pug|badh|bad|ghat|jhar|chadh|gir|uth)(?:chha|cha|chh|xa|la|lan|ne ?cha|ne ?chha|ne ?ho)\b|\b(?:kati|kaha|kasto|k) (?:samma )?(?:hola|pugla|huncha|hunchha|hunxa)\b|"
    r"(?:पुग्|बढ्|घट्|झर्|चढ्)(?:छ|ला|ने छ|नेछ)|कति होला|कस्तो होला|भोलि|पर्सि|अर्को (?:हप्ता|महिना|वर्ष)",
    re.I,
)
ADVICE = re.compile(
    r"\b(?:should|shall|can|must) (?:i|we)\b(?=.*\b(?:buy|sell|hold|invest|keep|exit|enter|get|add)\b)|\b(?:is|are) (?:it|this|now|\w+) (?:a |the )?(?:right|good|bad|worth)\b|\bworth (?:buying|selling|holding|investing|it)\b|"
    r"\bgood (?:time|buy|stocks?|shares?|investments?|compan(?:y|ies)|banks?|hydros?|entry|for)\b|\b(?:best|better|safest|top) (?:\w+ )?(?:to (?:buy|sell|hold|invest|own|get)|buys?|picks?|investments?)\b|\b(?:what|which)(?: \w+){0,3} to (?:buy|sell|hold|invest)\b|"
    r"\brecommend\w*|\bsuggest\w*|\badvi[cs]e\b|\b(?:buy|sell|hold) or (?:buy|sell|hold|not)\b|\bwhere (?:should|to|can) (?:i )?invest\b|\bmultibagger\w*|"
    r"\b(?:ramro|raamro|thik|uttam|best) (?:ho|hola|huncha|hunchha|chha?|cha|xa)\b|\bramro\W*$|\bramro (?:\w+ ){1,3}kun\b|\bkinne ki na\w*|\bkun (?:\w+ ){0,2}(?:ramro|kin\w*)\b|\b(?:kin|bech|thap|rakh)(?:u|um|am|aum|nu|na|ne)(?: ?(?:ki|ta|hola|parcha|parchha|parla|thik|ramro|huncha|hunchha|bela))?\W*$|"
    r"राम्रो|(?:किन्|बेच्|थप्)(?:नु|न|ने)(?: (?:पर्छ|हुन्छ|ठिक|ठीक|कि|बेला)|\W*$)|(?:किनौं|बेचौं|किनुँ|बेचुँ)",
    re.I,
)
#: "which share was the best last month" asks what was, and that is on record
WAS_GOOD = re.compile(
    r"\b(?:ramro|raamro) (?:bhayo|vayo|bho|thiyo|garyo|rahyo|chalyo)\b|राम्रो (?:भयो|थियो|गर्यो|गर्‍यो|रह्यो|चल्यो)", re.I
)

HELLO = re.compile(
    r"\W*(?:hi|hello|hey|namaste|namaskar|help|नमस्ते|नमस्कार|what can (?:you|i) (?:do|ask)(?: you| here)?|who are you|what are you)\W*",
    re.I,
)
THANKS = re.compile(
    r"\W*(?:thanks?(?: you)?|thank you(?: so much)?|dhanyabaa?d|धन्यवाद|ok(?:ay)?|great|good|nice)\W*", re.I
)

# ── what a word of the market means ──────────────────────────────────────────
MEANINGS: dict[str, str] = {
    r"p ?/ ?e(?: ratio)?|pe(?: ratio)?|price to earnings(?: ratio)?": "P/E is the price of a share divided by what the company earned for each share in a year. A P/E of 20 means you pay Rs 20 for each rupee of yearly profit.",
    r"p ?/ ?b(?: ratio)?|pb(?: ratio)?|price to book(?: ratio)?": "P/B is the price of a share divided by its book value. A P/B of 2 means you pay Rs 2 for each rupee the company owns after its debts.",
    r"eps|earnings per share": "EPS is the profit of a company divided by the number of its shares: what it earned for each share.",
    r"book value": "Book value is what the company owns after its debts, divided by the number of its shares.",
    r"roe|return on equity": "ROE is the yearly profit of a company as a percent of the money its owners have in it.",
    r"dividend yield": "Dividend yield is the yearly cash dividend as a percent of the share price. In Nepal a cash dividend is a percent of the face value, usually Rs 100, so the yield is much smaller than the percent that is announced.",
    r"book ?close(?: date)?": "Book close is the day the company closes its list of owners. You must own the share before that day to get the dividend, the bonus shares or the right to vote.",
    r"bonus shares?|bonus": "Bonus shares are new shares a company gives its owners instead of cash. You own more shares, and the price of each is adjusted down by as much, so the gift alone does not make you richer.",
    r"right shares?|rights issue": "Right shares are new shares that the owners of a company may buy first, usually at the face value of Rs 100.",
    r"market cap(?:itali[sz]ation)?|market value": "Market cap is the price of one share times the number of all shares: what the whole company is worth on the market.",
    r"turnover": "Turnover is the money that changed hands: the price of every trade times its shares, added up.",
    r"volume": "Volume is the number of shares that changed hands.",
    r"circuit(?: breaker)?": "The circuit is the most a share may rise or fall in one day. At that limit nobody can trade it at a price further away on that day.",
    r"wacc": "WACC is your average cost for one share: all you paid, fees included, divided by the shares you own.",
}
ASKS_MEANING = re.compile(
    r"^\W*(?:what(?:'s| is| are| does| do)|explain|define|(?:the )?meaning of)\s+(?:the |a |an )?(?P<a>[^?]+?)(?: (?:mean|means|stand for))?\W*$|"
    r"^\W*(?P<b>[^?]+?) (?:bhaneko|bhannale|vaneko|meaning)(?: (?:ke|k)(?: ho)?)?\W*$|^\W*(?P<c>[^?]+?) (?:भनेको|भन्नाले)(?: के)?(?: हो)?\W*$",
    re.I,
)

# ── Nepali ───────────────────────────────────────────────────────────────────
#: (Roman letters, Nepali script, the English that stands in its place). Tried from the top.
GLOSS: tuple[tuple[str, str, str], ...] = (
    (r"sab(?:ai|e)? ?bhanda (?:badhi|dherai|thulo)|sabse (?:badhi|dherai)", "सबै ?भन्दा (?:बढी|धेरै|ठूलो)", "most"),
    (r"sab(?:ai|e)? ?bhanda (?:kam|thorai|sano)", "सबै ?भन्दा (?:कम|थोरै|सानो)", "least"),
    (r"sab(?:ai|e)? ?bhanda sasto", "सबै ?भन्दा सस्तो", "cheapest"),
    (r"sab(?:ai|e)? ?bhanda mah?an?go", "सबै ?भन्दा महँगो", "expensive"),
    (r"sab(?:ai|e)? ?bhanda", "सबै ?भन्दा", "most"),
    (r"mero|hamro|mera|maile|mailey|mailai|malai|ma ?sanga|aafno|afno", "मेरो|मेरा|मैले|मलाई|मसँग|हाम्रो|आफ्नो", "my"),
    (r"bh[ao]u?u|vau|vaau|mulya|mulye|daam|dam", "भाउ|मूल्य|मुल्य|दाम", "price"),
    (r"kati ma (?:cha|chha|xa|6)", "कतिमा छ|कति मा छ", "price"),
    (r"nafa|naafa|munafa|faida|kamai|kamayo|kamaye\w*", "नाफा|फाइदा|मुनाफा|कमायो|कमाइ", "profit"),
    (r"labh?an?sh?a?|lavansh?a?|dibidend|divident|dividand|devidend|dividen|nagad", "लाभांश|डिभिडेन्ड|नगद", "dividend"),
    (r"bonas|bonuss", "बोनस", "bonus"),
    (r"hakprada?", "हकप्रद", "rights"),
    (r"book ?clo[sz]\w*|kitab banda", "बुक ?क्लोज", "book close"),
    (r"kitabi? mulya|buk ?valu\w*|bookvalue|book valu", "किताबी मूल्य|बुक भ्यालु", "book value"),
    (r"karobar rakam|turn ?over|turnovar|tunover", "कारोबार रकम|टर्नओभर", "turnover"),
    (r"karobar\w*|karovar", "कारोबार", "volume"),
    (r"bajar|bazar|bazaar|bazzar", "बजारको|बजार|नेप्से", "nepse"),
    (r"kshetra|chhetra|sektar|secter", "क्षेत्र|सेक्टर", "sector"),
    (r"haidro\w*|jalabidh?yut|bijuli company", "हाइड्रोपावर|हाइड्रो|जलविद्युत|जल विद्युत", "hydropower"),
    (r"laghu ?bitt?a|maikro ?finan\w*", "लघुवित्त|माइक्रोफाइनान्स", "microfinance"),
    (r"bikas bank\w*", "विकास बैंक(?:हरू)?", "development banks"),
    (r"banijya bank\w*|bank ?haru\w*", "वाणिज्य बैंक(?:हरू)?|बैंकहरू|बैंक|बैङ्क", "commercial banks"),
    (r"nirjiwan bima\w*|nirjeevan bima\w*", "निर्जीवन बीमा", "non-life insurance"),
    (r"jiwan bima\w*|jeevan bima\w*", "जीवन बीमा", "life insurance"),
    (r"bima|beema", "बीमा", "insurance"),
    (r"hotel ?haru", "होटल", "hotels"),
    (r"ghat(?:yo|eko|e|eka|yeko)|jhar(?:yo|eko|e|eka)|gir(?:yo|eko)", "घट्यो|घटेको|घटेका|घटे|झर्यो|झर्‍यो|झरेको", "fell"),
    (r"badh(?:yo|eko|e|eka|yeko)|bad(?:yo|eko|e)|chadh(?:yo|eko)|uth(?:yo|eko)", "बढ्यो|बढेको|बढेका|बढे|चढ्यो", "rose"),
    (r"farak|fadak", "फरक", "difference"),
    (r"tulana(?: gara?| garnus)?", "तुलना(?: गर)?", "compare"),
    (r"bhanda", "भन्दा", "than"),
    (r"badhi|dherai|thulo|ucha", "बढी|धेरै|ठूलो|उच्च", "most"),
    (r"kam|thorai|saano|sano", "कम|थोरै|सानो", "least"),
    (r"sasto", "सस्तो", "cheap"),
    (r"mah?an?go", "महँगो|महंगो", "expensive"),
    (
        r"kasto (?:cha|chha|chaa|xa|6)|k(?:e)? (?:cha|chha|xa) (?:halat|khabar|haal)|haalat|halat",
        "कस्तो छ|हालत|के छ खबर",
        "how is doing",
    ),
    (r"kasto (?:bhayo|vayo|bho|rahyo|garyo|thiyo)", "कस्तो (?:भयो|रह्यो|गर्यो|गर्‍यो|थियो)", "how did"),
    (r"asamanya|anautho", "असामान्य|अनौठो", "unusual"),
    (r"kati (?:ota|wata|kitta)", "कति वटा|कतिवटा|कति कित्ता", "how many"),
    (r"kati", "कति", "how much"),
    (r"kun(?: ?(?:chai|kun))?", "कुनकुन|कुन", "which"),
    (r"kahile|kaile", "कहिले", "when"),
    (r"kina(?! (?:na|ne))|karan", "किन(?![्ेन])|कारण", "why"),
    (r"samachar|khabar", "समाचार|खबर", "news"),
    (r"sun ?ko|suna|sunko", "सुनको|सुन", "gold"),
    (r"byaj ?dar|byaj", "ब्याज(?:दर)?", "interest rates"),
    (r"kin(?:e|eko|yeko|eu|yo)", "किनेको|किने|किनेँ", "bought"),
    (r"bech(?:e|eko|yeko|eu|yo)", "बेचेको|बेचे|बेचेँ", "sold"),
    (r"company ?haru|kampani\w*", "कम्पनीहरू|कम्पनी", "companies"),
    (r"sh?eya?r ?haru|seyar|sheyar", "सेयरहरू|शेयरहरू|सेयर|शेयर", "shares"),
    (r"tin mahi?ne|traimasik|traimaasik", "त्रैमासिक|त्रैमास", "quarterly report"),
    (r"dekha(?:u|unu|unus)\w*|bhan(?:nus|a|nu)|bata(?:u|unus)\w*", "देखाउ\\S*|भन्नुस्|बताउ\\S*", "show"),
)
_ROMAN = re.compile(
    r"(?<![\w'])(?:" + "|".join(f"(?P<g{i}>{r})" for i, (r, _, _) in enumerate(GLOSS)) + r")(?!\w)", re.I
)
#: an ending may be written onto a Nepali word ("भाउको"), so only its beginning has to stand free
_SCRIPT = re.compile(
    r"(?<![\u0900-\u097f])(?:"
    + "|".join(f"(?P<g{i}>{s})" for i, (_, s, _) in enumerate(GLOSS))
    + r")(?![\u0901-\u0903\u093a-\u094d])"
)

#: words that change nothing in a question
FILLER = frozenset(
    (
        "the a an of in on at to is are was were be being has have had does will would can could and or but so then as by for from with into over there here "
        "what which how much many whose when me please pls kindly just also still now currently right current latest recent recently newest last ever between among amongst both each every any all some one ones two three both "
        "tell show give say list find get know see want like need let us hey hi ok okay thanks you your he sir dai bro share shares stock stocks scrip scrips company companies firm firms sector sectors "
        "who amount percent percentage rs rupees npr value values figure figures ratio name names level levels point points day days week month year date dates time since during until till within "
        "announced announce announcing declared declare gave given give gives pay pays paid paying made make makes come came comes coming due get got go goes went traded trade trading trades nepal "
        "k ke ko ka ki ma le lai ra ani ta ni nai chai po hai la cha chha xa 6 ho hun thiyo thyo bhayo vayo bho garyo diyo diyeko dieko yo tyo haru pani matra bhitra samma dekhi bata sanga kasto kasari hajur dinus dinu deu "
        "को का की मा ले लाई र त नै छ छन् हो हुन् थियो भयो गर्यो गर्‍यो दियो दिएको यो त्यो हरू पनि मात्र सम्म देखि बाट सँग कस्तो के मलाई ल ती यी"
    ).split()
)

#: words that carry a question, for the ones typed in a hurry: "proffit", "dividnd"
CARRY = (
    "price profit dividend dividends portfolio earnings sector market compare worth moving highest lowest largest biggest cheapest yesterday unusual volume turnover hydropower microfinance insurance "
    "commercial development manufacturing watchlist quarterly bonus yield banks hotels companies gainers losers fallen today monday tuesday wednesday thursday friday sunday january february march april august "
    "september october november december report value traded performance doing"
).split()

# ── companies ────────────────────────────────────────────────────────────────
#: names people type for a symbol; several are kept apart by "|". Symbols need no line here.
COMPANIES: dict[str, str] = {
    "ADBL": "Agricultural Development Bank|Krishi Bikas Bank",
    "CZBIL": "Citizens Bank International|Citizens Bank",
    "EBL": "Everest Bank",
    "GBIME": "Global IME Bank|Global IME",
    "HBL": "Himalayan Bank",
    "KBL": "Kumari Bank",
    "LSL": "Laxmi Sunrise Bank|Laxmi Sunrise",
    "MBL": "Machhapuchchhre Bank|Machhapuchhre Bank|Machapuchre Bank",
    "NABIL": "Nabil Bank",
    "NBL": "Nepal Bank Limited|Nepal Bank",
    "NICA": "NIC Asia Bank|NIC Asia",
    "NIMB": "Nepal Investment Mega Bank",
    "NMB": "NMB Bank",
    "PCBL": "Prime Commercial Bank|Prime Bank",
    "PRVU": "Prabhu Bank",
    "SANIMA": "Sanima Bank",
    "SBI": "Nepal SBI Bank|Nepal SBI|SBI Bank",
    "SBL": "Siddhartha Bank",
    "SCB": "Standard Chartered Bank|Standard Chartered",
    "EDBL": "Excel Development Bank",
    "GBBL": "Garima Bikas Bank|Garima Bikas",
    "JBBL": "Jyoti Bikas Bank|Jyoti Bikas",
    "KSBBL": "Kamana Sewa Bikas Bank|Kamana Sewa",
    "LBBL": "Lumbini Bikas Bank|Lumbini Bikas",
    "MLBL": "Mahalaxmi Bikas Bank|Mahalaxmi Bikas",
    "MNBBL": "Muktinath Bikas Bank|Muktinath Bikas|Muktinath",
    "SADBL": "Shangrila Development Bank|Shangrila Development",
    "SHINE": "Shine Resunga Development Bank|Shine Resunga",
    "ICFC": "ICFC Finance",
    "GFCL": "Goodwill Finance",
    "MFIL": "Manjushree Finance",
    "NFS": "Nepal Finance",
    "PFL": "Pokhara Finance",
    "PROFL": "Progressive Finance",
    "RLFL": "Reliance Finance",
    "GMFIL": "Guheshwori Merchant",
    "UPPER": "Upper Tamakoshi Hydropower|Upper Tamakoshi",
    "CHCL": "Chilime Hydropower|Chilime Hydro|Chilime Jalvidyut|Chilime",
    "BPCL": "Butwal Power Company|Butwal Power",
    "API": "Api Power Company|Api Power",
    "NHPC": "National Hydropower|National Hydro Power",
    "SHPC": "Sanima Mai Hydropower|Sanima Mai",
    "AHPC": "Arun Valley Hydropower|Arun Valley",
    "AKPL": "Arun Kabeli Power|Arun Kabeli",
    "SJCL": "Sanjen Jalavidhyut|Sanjen Hydropower",
    "RHPL": "Rasuwagadhi Hydropower|Rasuwagadhi Hydro",
    "NGPL": "Ngadi Group Power|Ngadi Group",
    "KPCL": "Kalika Power",
    "RADHI": "Radhi Bidyut",
    "RURU": "Ru Ru Jalvidut",
    "SAHAS": "Sahas Urja",
    "HDHPC": "Himal Dolakha Hydropower|Himal Dolakha",
    "UMHL": "United Modi Hydropower|United Modi",
    "UPCL": "Universal Power Company|Universal Power",
    "MEN": "Mountain Energy Nepal|Mountain Energy",
    "SHEL": "Singati Hydro Energy|Singati Hydro",
    "CHDC": "CEDB Hydropower",
    "NLIC": "Nepal Life Insurance|Nepal Life",
    "LICN": "Life Insurance Corporation Nepal|LIC Nepal",
    "NLICL": "National Life Insurance|National Life",
    "ALICL": "Asian Life Insurance|Asian Life",
    "CLI": "Citizen Life Insurance|Citizen Life",
    "RNLI": "Reliable Nepal Life Insurance|Reliable Nepal Life",
    "HLI": "Himalayan Life Insurance|Himalayan Life",
    "SNLI": "Sun Nepal Life Insurance|Sun Nepal Life",
    "SJLIC": "Surya Jyoti Life Insurance|Suryajyoti Life|Surya Jyoti Life",
    "ILI": "IME Life Insurance|IME Life",
    "SICL": "Shikhar Insurance",
    "NICL": "Nepal Insurance",
    "NLG": "NLG Insurance",
    "PRIN": "Prabhu Insurance",
    "HEI": "Himalayan Everest Insurance",
    "SALICO": "Sagarmatha Lumbini Insurance",
    "SGIC": "Sanima GIC Insurance|Sanima GIC",
    "SPIL": "Siddhartha Premier Insurance",
    "CBBL": "Chhimek Laghubitta|Chhimek Bikas|Chhimek",
    "SKBBL": "Sana Kisan Bikas|Sana Kisan Laghubitta",
    "NUBL": "Nirdhan Utthan|Nirdhan",
    "SWBBL": "Swabalamban Laghubitta|Swabalamban Bikas",
    "DDBL": "Deprosc Laghubitta|Deprosc Development",
    "FOWAD": "Forward Microfinance|Forward Community",
    "SHL": "Soaltee Hotel|Soaltee",
    "TRH": "Taragaon Regency|Taragaon",
    "OHL": "Oriental Hotels|Oriental Hotel",
    "CGH": "Chandragiri Hills|Chandragiri",
    "KDL": "Kalinchowk Darshan",
    "BANDIPUR": "Bandipur Cable Car",
    "HDL": "Himalayan Distillery",
    "SHIVM": "Shivam Cements|Shivam Cement|Shivam",
    "UNL": "Unilever Nepal|Unilever",
    "BNT": "Bottlers Nepal Terai",
    "GCIL": "Ghorahi Cement",
    "SARBTM": "Sarbottam Cement",
    "SONA": "Sonapur Minerals|Sonapur Cement",
    "CIT": "Citizen Investment Trust",
    "HIDCL": "Hydroelectricity Investment",
    "NIFRA": "Nepal Infrastructure Bank",
    "NRN": "NRN Infrastructure",
    "HATHY": "Hathway Investment",
    "NTC": "Nepal Telecom|Nepal Doorsanchar",
    "NRIC": "Nepal Reinsurance|Nepal Re-insurance",
    "HRL": "Himalayan Reinsurance|Himalayan Re-insurance",
    "BBC": "Bishal Bazar",
    "STC": "Salt Trading",
}
#: symbols that are ordinary words too, English or Nepali: "upper", "city", "men". In small letters
#: they mean the company only with something beside them that speaks of a company.
WORDY = frozenset(
    "API BANDIPUR BARUN CITY CREST HATHY JHAPA JOSHI MAKAR MANDU MATRI MEL MEN MERO NIL PIC PURE RAWA SAGAR SAHAS SAIL SHINE SONA SPIL STC SWASTIK UPPER".split()
)
#: never the company in small letters: "mero" is "my", "sona" is gold
_NEVER_IN_SMALL = frozenset({"MERO", "SONA"})
_OTHER_SENSE = re.compile(
    r"^upper (?:and lower |bollinger )?(?:bands?|circuits?|limits?|half|end|part|range|levels?)\b|^city (?:of|area|office)\b|^api (?:keys?|docs?|access)\b|^nil (?:return|balance)\b",
    re.I,
)
_COMPANY_AFTER = re.compile(
    r"^ ?(?:(?:ko|ka|ma|le|lai|को|मा|ले|लाई) ?)?(?:shares?|stocks?|price|bhau|mulya|ltp|p ?/ ?[eb]|eps|roe|bonus|dividends?|book ?clos\w*|limited|ltd|volume|turnover|profit|nafa|सेयर|शेयर|मूल्य|भाउ|लाभांश|बोनस)\b"
    r"|^ (?:drops?|falls?|fell|rises?|rose|moves?|closed?|trades|gave|ghat\w*|badh\w*|kasto|doing)\b",
    re.I,
)
_COMPANY_BEFORE = re.compile(
    r"\b(?:shares? (?:of|in)|(?:price|p ?/ ?e|dividend|profit|volume) of|stocks?|company|how is|how did|compare|and|vs) $",
    re.I,
)

# -- a symbol in Nepali script: नबिल, एनटीसी ----------------------------------- #
_LETTERS = {
    "डब्लु": "W",
    "डब्ल्यु": "W",
    "एक्स": "X",
    "क्यु": "Q",
    "क्यू": "Q",
    "जेड": "Z",
    "एच": "H",
    "एफ": "F",
    "एल": "L",
    "एम": "M",
    "एन": "N",
    "एस": "S",
    "आर": "R",
    "आइ": "I",
    "आई": "I",
    "वाई": "Y",
    "वाइ": "Y",
    "भी": "V",
    "बी": "B",
    "बि": "B",
    "सी": "C",
    "सि": "C",
    "डी": "D",
    "डि": "D",
    "जी": "G",
    "जि": "G",
    "जे": "J",
    "के": "K",
    "पी": "P",
    "पि": "P",
    "टी": "T",
    "टि": "T",
    "यू": "U",
    "यु": "U",
    "ए": "A",
    "ई": "E",
    "इ": "E",
    "ओ": "O",
}
_SPELLED = re.compile("|".join(sorted(_LETTERS, key=len, reverse=True)))
_CONSONANTS = dict(
    zip(
        "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह",
        "k kh g gh ng ch chh j jh ny t th d dh n t th d dh n p ph b bh m y r l v sh sh s h".split(),
    )
)
_VOWELS = {"अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au"}
_SIGNS = {
    "ा": "a",
    "ि": "i",
    "ी": "i",
    "ु": "u",
    "ू": "u",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ं": "n",
    "ँ": "",
    "्": "",
    "़": "",
}


def _in_roman(text: str) -> str:
    out = ""
    for i, ch in enumerate(text):
        after = text[i + 1] if i + 1 < len(text) else ""
        out += (
            _CONSONANTS[ch] + ("a" if after and after not in _SIGNS else "")
            if ch in _CONSONANTS
            else _VOWELS.get(ch, _SIGNS.get(ch, ""))
        )
    return out


def _symbol_in_script(text: str, names: Iterable[str]) -> str:
    """NABIL out of "नबिल", NTC out of "एनटीसी"; "" when it spells no symbol exactly."""
    spelled, rest = "", text
    while x := _SPELLED.match(rest):
        spelled, rest = spelled + _LETTERS[x[0]], rest[x.end() :]
    s = spelled if not rest and len(spelled) >= 3 else _in_roman(text).upper()
    return s if len(s) >= 3 and s in names and s not in WORDY else ""


# ── reading words ────────────────────────────────────────────────────────────
def plain(text: str) -> str:
    """One way to write digits, dashes, quotes and spaces, whichever script they came in."""
    out = []
    for ch in unicodedata.normalize("NFC", text):
        if unicodedata.category(ch) == "Nd":
            ch = str(unicodedata.digit(ch))
        out.append(
            {
                "−": "-",
                "‑": "-",
                "–": "-",
                "—": " - ",
                "’": "'",
                "‘": "'",
                "“": '"',
                "”": '"',
                "।": ".",
                "\u200d": "\u200d",
            }.get(ch, ch)
        )
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _means_company(text: str, start: int, end: int, symbol: str) -> bool:
    """Does the word there that spells ``symbol`` mean the company, and not the ordinary word?"""
    if text[start:end].isupper() or symbol not in WORDY:
        return True
    if symbol in _NEVER_IN_SMALL or _OTHER_SENSE.match(text[start:]):
        return False
    return bool(_COMPANY_AFTER.match(text[end:]) or _COMPANY_BEFORE.search(text[:start]))


def _long_names(names: Iterable[str]) -> list[tuple[str, str]]:
    known = set(names)
    pairs = [(n, s) for s, alias in COMPANIES.items() if s in known for n in alias.split("|")]
    return sorted(pairs, key=lambda x: -len(x[0]))


def companies_in(text: str, names: Iterable[str]) -> tuple[list[str], str]:
    """(the symbols a question names, in its order; the question without them)."""
    known = set(names)
    found: list[tuple[int, str]] = []

    def take(m: re.Match[str], symbol: str) -> str:
        found.append((m.start(), symbol))
        return " " * len(m[0])

    for name, symbol in _long_names(known):
        text = re.sub(
            rf"(?<!\w){re.escape(name)}(?: (?:limited|ltd\.?|company))?(?:'s)?(?!\w)",
            lambda m, s=symbol: take(m, s),
            text,
            flags=re.I,
        )
    whole = text
    text = re.sub(
        r"(?<![\w/])[A-Za-z][A-Za-z0-9]+(?:/\d\d)?(?:'s)?(?![\w/])",
        lambda m: (
            take(m, s)
            if (s := m[0].upper().removesuffix("'S")) in known
            and _means_company(whole, m.start(), m.start() + len(s), s)
            else m[0]
        ),
        text,
    )
    for m in re.finditer(r"[\u0900-\u0963\u0970-\u097f\u200d]+", text):
        bare = re.sub("(?:को|मा|ले|लाई|का|की|बाट|र)$", "", m[0])
        if s := next((s for w in (m[0], bare) if (s := _symbol_in_script(w, known))), ""):
            text = text[: m.start()] + take(m, s) + text[m.end() :]
    return list(dict.fromkeys(s for _, s in sorted(found))), text


def english(text: str) -> str:
    """The question with its Nepali words put into English."""

    def put(m: re.Match[str]) -> str:
        return f" {GLOSS[int(str(m.lastgroup)[1:])][2]} "

    text = _ROMAN.sub(put, text)
    return _SCRIPT.sub(put, text) if re.search(r"[\u0900-\u097f]", text) else text


def spelled_right(unknown: Iterable[str]) -> dict[str, str]:
    """For words typed in a hurry: {"proffit": "profit"}. Only a word that is very close to one of CARRY."""
    out = {}
    for w in unknown:
        if len(w) >= 5 and w.lower() not in CARRY and (near := difflib.get_close_matches(w.lower(), CARRY, 1, 0.82)):
            out[w] = near[0]
    return out


def near_companies(unknown: Iterable[str], names: Iterable[str]) -> list[str]:
    """Symbols that a mistyped word may mean: they are offered, never taken."""
    known = sorted(set(names))
    by_word: dict[str, str] = {}
    for name, symbol in _long_names(known):
        for w in re.findall(r"[a-z]{5,}", name.lower()):
            by_word.setdefault(w, symbol)
    out: list[str] = []
    for w in unknown:
        if len(w) >= 3:
            out += difflib.get_close_matches(w.upper(), known, 3, 0.74 if len(w) > 3 else 0.8)
        if len(w) >= 5:
            out += [by_word[n] for n in difflib.get_close_matches(w.lower(), list(by_word), 2, 0.84)]
    return list(dict.fromkeys(out))[:3]
