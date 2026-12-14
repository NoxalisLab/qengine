"""Prompts of the benchmarks.

PROMPTS: the 24 prompts of the output-identity and sampling tests (outputs.py, reread.py, dist.py),
unchanged since the first run so that captures stay comparable. Indices: 0-4 French prose, 5-9 English
prose and technical text, 10-15 code, 16-19 mathematics and reasoning, 20-23 security and
administration. The sampling-distribution test uses prompts 0, 10 and 16.

LEGACY_PROMPTS: the one prose and the one code prompt behind the figures published on 13 December
2026 (speed.py --legacy re-measures them as they were measured).

HELD_OUT: the prompts of speed.py, 30 per category (French prose, English prose, code). They were
written on 13 December 2026 for this benchmark, after the retrained draft head (mtp2) had been
trained, and were never used to train or select it. The training set of that head is not part of
this repository, so the absence of overlap is a statement of procedure, not something a reader can
check. speed_prompts(category, long) gives the 30 prompts of a category, asking for about 400 words
(500-token runs) or for a long answer (4000-token runs).

FOLLOW_UPS: the ten user turns of the multi-turn case.
"""

PROMPTS = [
 "Ecris un texte de 300 mots sur l histoire des phares en Bretagne.",
 "Explique simplement, en francais, pourquoi le ciel est bleu et pourquoi les couchers de soleil sont rouges.",
 "Redige une lettre de motivation pour un poste d administrateur systeme Linux dans une PME.",
 "Raconte en quelques paragraphes la construction du canal de Suez.",
 "Resume les avantages et les inconvenients du teletravail pour une equipe de dix personnes.",
 "Write a 300-word essay on how the printing press changed European society.",
 "Explain how TCP congestion control works, covering slow start and congestion avoidance.",
 "Describe the life cycle of a star like the Sun, from nebula to white dwarf.",
 "Write a short story about a lighthouse keeper who finds a message in a bottle.",
 "Compare PostgreSQL and SQLite: when should each be used?",
 "Write a complete Python module implementing an LRU cache with TTL, thread safety, and unit tests.",
 "Write a Go function that merges overlapping intervals, with table-driven tests.",
 "Write a Bash script that rotates log files older than 7 days and compresses them, with error handling.",
 "Implement a binary search tree in Rust with insert, contains and in-order traversal.",
 "Write a SQL schema for a small library (books, members, loans) and three useful queries.",
 "Write a JavaScript debounce function and explain each line.",
 "Solve step by step: a train leaves at 9:15 at 80 km/h, another leaves the same station at 10:00 at 110 km/h in the same direction. When does the second catch up?",
 "Prove that the square root of 2 is irrational.",
 "Compute the derivative of x^3 * sin(x) and explain each step.",
 "A fair die is rolled three times. What is the probability that the sum is 10? Show the reasoning.",
 "Explain what a SQL injection is and how parameterised queries prevent it.",
 "Describe how TLS 1.3 establishes a session, step by step.",
 "List the steps to harden SSH on a Debian server and justify each one.",
 "Explain the difference between symmetric and asymmetric encryption with one example of each.",
]
assert len(PROMPTS) == 24
DIST_PROMPTS = (0, 10, 16)

LEGACY_PROMPTS = {
    "prose": "Ecris un texte de 400 mots sur l histoire des phares en Bretagne.",
    "code": "Write a complete Python module implementing an LRU cache with TTL, thread safety, and unit tests.",
}
WARMUP_PROMPT = "Bonjour"

_FR = [
    "la domestication du cheval dans les steppes d Asie centrale", "le fonctionnement d une ecluse sur un canal",
    "la vie quotidienne dans un monastere cistercien au douzieme siecle", "la formation des dunes littorales",
    "l invention du metier a tisser Jacquard", "le role des abeilles dans la pollinisation des vergers",
    "la construction des cathedrales gothiques", "le cycle de l eau en montagne",
    "l histoire du chemin de fer transsiberien", "la fabrication artisanale du papier",
    "les marees et leur influence sur la peche a pied", "la naissance de l imprimerie a Lyon",
    "le metier de souffleur de verre", "la migration des oies sauvages", "l organisation d un marche medieval",
    "la decouverte de la penicilline", "le travail d un luthier", "la culture du riz en terrasses",
    "l histoire des cartes marines portulans", "le fonctionnement d un moulin a vent",
    "la vie d un gardien de refuge en haute montagne", "la restauration d une fresque ancienne",
    "le commerce du sel au Moyen Age", "la formation des orages d ete", "l apprentissage d un compagnon charpentier",
    "l histoire du telegraphe optique de Chappe", "la recolte du liege au Portugal", "le reseau des voies romaines en Gaule",
    "la conservation des semences anciennes", "le travail de nuit dans une boulangerie de quartier",
]
_EN = [
    "how tide mills worked on the Atlantic coast", "the daily routine of a medieval scriptorium", "why bridges need expansion joints",
    "the history of the metric system", "how a mechanical watch keeps time", "the life cycle of a salmon",
    "how the Dutch reclaimed land from the sea", "the invention of the sextant", "why some volcanoes erupt explosively",
    "the work of a railway signalman in the 1920s", "how vaccines train the immune system", "the building of the Panama Canal",
    "how a pipe organ produces sound", "the trade routes of the Hanseatic League", "why leaves change colour in autumn",
    "the restoration of an old wooden boat", "how a public library decides which books to keep", "the first transatlantic telegraph cable",
    "how glaciers shape a valley", "the craft of dry stone walling", "how a city water supply is kept safe",
    "the story of the Rosetta Stone", "how honey is made and harvested", "the design of a lighthouse lens",
    "why ships float and how they are loaded", "the work of a court stenographer", "how a seed bank stores its collection",
    "the history of the bicycle", "how weather forecasts are made", "a night shift in a hospital laboratory",
]
_CODE = [
    "a Python module implementing a token-bucket rate limiter with unit tests",
    "a Go package for a concurrent worker pool with graceful shutdown and tests",
    "a Rust library that parses and evaluates arithmetic expressions with operator precedence, with tests",
    "a TypeScript class implementing an event emitter with typed events and unit tests",
    "a C program that implements a growable hash map with open addressing and a small test main",
    "a Python command-line tool that deduplicates files by content hash, with argparse and tests",
    "a Java class implementing a thread-safe bounded blocking queue with JUnit tests",
    "a SQL schema and queries for an inventory system with stock movements and a monthly report",
    "a Bash script that backs up a directory with rotation and integrity checks, with error handling",
    "a Python implementation of the A* path-finding algorithm on a grid, with tests",
    "a Go HTTP middleware chain for logging, request ids and timeouts, with tests",
    "a Rust command-line program that counts word frequencies in files given as arguments, with tests",
    "a JavaScript module that implements a retry helper with exponential backoff and jitter, with tests",
    "a Python class for an interval tree supporting insert and overlap queries, with unit tests",
    "a C++ template for a fixed-capacity ring buffer with iterators and a test program",
    "a Python module that validates and normalises IBAN numbers, with unit tests",
    "a Go program that tails several log files concurrently and merges the lines by timestamp",
    "a Kotlin data model and repository for a to-do list with an in-memory implementation and tests",
    "a Python implementation of a trie with prefix search and deletion, with unit tests",
    "a Rust module implementing a simple key-value store persisted to an append-only file, with tests",
    "a Python script that converts CSV files to JSON lines with type inference, with tests",
    "a TypeScript function library for date ranges (overlap, merge, split by day) with unit tests",
    "a C program that reads a text file and prints a histogram of line lengths",
    "a Python module implementing a small publish-subscribe message bus with asyncio and tests",
    "a Go implementation of a least-frequently-used cache with tests and benchmarks",
    "a Ruby class that parses semantic version strings and compares them, with tests",
    "a Python implementation of Dijkstra's algorithm with a binary heap, with unit tests",
    "a Java program that implements a simple bank ledger with transfers and overdraft checks, with tests",
    "a Python module that computes text diffs line by line (longest common subsequence), with tests",
    "a Rust function library for matrix operations (multiply, transpose, determinant) with tests",
]
assert len(_FR) == len(_EN) == len(_CODE) == 30
HELD_OUT = {"prose_fr": _FR, "prose_en": _EN, "code": _CODE}
_TEMPLATES = {
    "prose_fr": ("Ecris un texte d environ 400 mots sur %s.",
                 "Ecris un texte tres detaille, d au moins 3000 mots, organise en nombreuses sections, sur %s."),
    "prose_en": ("Write an essay of about 400 words on %s.",
                 "Write a very detailed essay of at least 3000 words, organised in many sections, on %s."),
    "code": ("Write %s.",
             "Write %s. Make it complete and production-grade: full documentation comments, exhaustive tests, and a long usage guide after the code."),
}
CATEGORIES = tuple(HELD_OUT)


def speed_prompts(category, long=False):
    return [_TEMPLATES[category][1 if long else 0] % t for t in HELD_OUT[category]]


FOLLOW_UPS = [
    "Explain how a suspension bridge carries its load.",
    "Which part fails first when such a bridge is overloaded, and why?",
    "Summarise your two previous answers in five bullet points.",
    "Now explain the same thing to a ten-year-old.",
    "What maintenance does the main cable need over fifty years?",
    "Compare with a cable-stayed bridge: three differences.",
    "Give one historical failure and what engineers learned from it.",
    "Write a short checklist for a visual inspection.",
    "Translate that checklist into French.",
    "Finally, suggest three further readings, with one line on each.",
]
