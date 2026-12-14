"""Three AI-themed projects, each built by four agents. Contract (SPEC), agents, provided files, smoke test."""

COMMON_RULES = "Python 3.12 or later, standard library only (pytest for the tests). No network access, no API key."

# ---------------------------------------------------------------- 1. MCP Forge
MCP_SPEC = """Project `mcpforge`: a minimal MCP (Model Context Protocol) server over stdio: JSON-RPC 2.0, one JSON message per line.
""" + COMMON_RULES + """

Shared contract (do not change it; other engineers write the other modules against it):

mcpforge/protocol.py
  PARSE_ERROR = -32700, INVALID_REQUEST = -32600, METHOD_NOT_FOUND = -32601, INVALID_PARAMS = -32602, INTERNAL_ERROR = -32603
  class RPCError(Exception): __init__(self, code, message, data=None); attributes code, message, data
  parse_message(line: str) -> dict
      RPCError(PARSE_ERROR) if the line is not JSON; RPCError(INVALID_REQUEST) unless it is a dict with "jsonrpc" == "2.0"
      and either a string "method" (request or notification) or an "id" with "result" or "error" (response)
  is_notification(msg: dict) -> bool          # a request without "id"
  make_result(id, result) -> {"jsonrpc": "2.0", "id": id, "result": result}
  make_error(id, code, message, data=None) -> {"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}  ("data" key only when not None)
  encode(msg: dict) -> str                     # compact JSON on one line, ending with exactly one "\\n"

mcpforge/tools.py
  class ToolRegistry:
    register(name, description, input_schema: dict, func)   # func(**arguments) -> str; ValueError on a duplicate name
    list() -> list of {"name", "description", "inputSchema"} in registration order
    call(name, arguments: dict) -> {"content": [{"type": "text", "text": str}], "isError": bool}
        KeyError if the tool is unknown; a missing required argument (inputSchema["required"]) or any exception
        raised by func gives isError True with the error message as text
  safe_eval(expression: str) -> int | float   # ast based: numbers, + - * / // % **, unary + and -, parentheses;
        anything else (names, calls, attributes, strings...) -> ValueError; an exponent above 100 -> ValueError
  default_registry(notes_dir) -> ToolRegistry with three tools:
    "calculate"    {"expression": string}                 -> str(safe_eval(expression)); a float with an integer value is shown without ".0" ("14")
    "search_notes" {"query": string, "limit": integer (optional, default 5)}
        case-insensitive substring search in the *.md and *.txt files under notes_dir (recursive, sorted paths);
        one line per matching line: "<path relative to notes_dir, / separators>:<line number from 1>: <line stripped>",
        at most limit lines, joined with "\\n"; the text "no match" when nothing is found
    "read_file"    {"path": string}                       -> content of a file under notes_dir; a path that resolves
        outside notes_dir (.., absolute path, symlink) or a missing file raises, hence isError True

mcpforge/server.py
  PROTOCOL_VERSION = "2025-06-18"
  class MCPServer(registry, name="mcpforge", version="0.1.0"):
    handle(msg: dict) -> dict | None           # None for every notification
      "initialize" -> {"protocolVersion": PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": {"name": name, "version": version}}
      "notifications/initialized" -> None
      "ping" -> {}
      "tools/list" -> {"tools": registry.list()}
      "tools/call" params {"name", "arguments" (optional, default {})} -> the result of registry.call;
          unknown tool or missing name -> error INVALID_PARAMS
      unknown method -> error METHOD_NOT_FOUND; an unexpected exception -> INTERNAL_ERROR
    handle_line(line: str) -> str | None       # parse_message + handle + encode; an RPCError while parsing answers with "id": null
    serve(stdin, stdout)                       # reads lines until EOF, skips blank lines, writes and flushes each response
  main(argv=None): argparse --notes DIR (default "."); MCPServer(default_registry(DIR)).serve(sys.stdin, sys.stdout).
  `python -m mcpforge.server` must call main(). Nothing but JSON-RPC messages may be written on stdout.

mcpforge/client.py
  class MCPClient(cmd: list[str]): starts the server as a subprocess (text pipes on stdin and stdout); context manager (close() on exit)
    request(method, params=None) -> the "result" (raises protocol.RPCError on an error response); ids are 1, 2, 3...
    notify(method, params=None)
    initialize() -> the result of "initialize", then sends the "notifications/initialized" notification
    list_tools() -> list of tool names
    call_tool(name, **arguments) -> the text of the first content item; raises RuntimeError(text) when isError is True
    close()                                    # closes stdin, waits for the process (kills it after 5 s)
  main(argv=None) -> int: `python -m mcpforge.client --notes DIR TOOL [key=value ...]` starts
      [sys.executable, "-m", "mcpforge.server", "--notes", DIR], initializes, calls TOOL with the arguments (each value
      parsed as JSON when possible, else kept as a string), prints the text and returns 0; on any error prints
      "error: <reason>" on stderr and returns 1. `python -m mcpforge.client` must call sys.exit(main()).
"""

MCP_AGENTS = {
    "protocol": {"files": ["mcpforge/protocol.py", "tests/test_protocol.py"], "deps": [], "test": "tests/test_protocol.py",
                 "task": "Write mcpforge/protocol.py and tests/test_protocol.py (at least 10 tests: valid requests, notifications and responses, every invalid case, the error codes, encode)."},
    "tools": {"files": ["mcpforge/tools.py", "tests/test_tools.py"], "deps": [], "test": "tests/test_tools.py",
              "task": "Write mcpforge/tools.py and tests/test_tools.py (at least 12 tests: safe_eval accepted and refused expressions, the registry, each default tool on notes written under tmp_path, path traversal refused)."},
    "server": {"files": ["mcpforge/server.py", "tests/test_server.py"], "deps": ["protocol", "tools"], "test": "tests/test_server.py",
               "task": "Write mcpforge/server.py and tests/test_server.py (at least 10 tests: every method through handle() and handle_line(), the error codes, notifications get no answer, serve() with io.StringIO). protocol.py and tools.py are written by colleagues following the contract; import them, do not rewrite them."},
    "client": {"files": ["mcpforge/client.py", "README.md", "tests/test_client.py"], "deps": ["protocol", "tools", "server"], "test": "tests/test_client.py",
               "task": "Write mcpforge/client.py, README.md (what MCP is in two sentences, how to run the server, the client and the tests, the tools) and tests/test_client.py: the tests start the real server with MCPClient([sys.executable, '-m', 'mcpforge.server', '--notes', str(tmp_path)]) and also call main([...]) with capsys (at least 6 tests, including a tool error and an unknown tool). The other modules are written by colleagues following the contract; import them, do not rewrite them."},
}

MCP_SMOKE = r"""
mkdir -p /tmp/notes/sub; echo "Meeting with Ada about the GPU budget" > /tmp/notes/a.md; echo "Buy milk" > /tmp/notes/sub/b.txt; echo "outside" > /tmp/outside.txt
python3 -m mcpforge.client --notes /tmp/notes calculate expression="2*(3+4)"
python3 -m mcpforge.client --notes /tmp/notes search_notes query=gpu
python3 -m mcpforge.client --notes /tmp/notes read_file path=../outside.txt; echo "traversal rc=$?"
printf '%s\n' '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' '{"jsonrpc":"2.0","method":"notifications/initialized"}' '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' '{"jsonrpc":"2.0","id":3,"method":"nope"}' 'not json' | timeout 20 python3 -m mcpforge.server --notes /tmp/notes > /tmp/out.jsonl
python3 - <<'PY'
import json
m = [json.loads(l) for l in open('/tmp/out.jsonl') if l.strip()]
assert [x.get('id') for x in m] == [1, 2, 3, None], m
assert m[0]['result']['protocolVersion'] == '2025-06-18'
assert sorted(t['name'] for t in m[1]['result']['tools']) == ['calculate', 'read_file', 'search_notes']
assert m[2]['error']['code'] == -32601 and m[3]['error']['code'] == -32700
print('jsonrpc ok')
PY
"""
MCP_WANT = ["14", "a.md:1: Meeting with Ada about the GPU budget", "traversal rc=1", "jsonrpc ok"]

# ---------------------------------------------------------------- 2. RAG Pocket
RAG_SPEC = """Project `ragpocket`: a local mini RAG (retrieval-augmented answering) over Markdown notes: chunking, a hand-written
BM25 index, and extractive answers that cite their sources. """ + COMMON_RULES + """ No embedding model, no LLM call.

Shared contract (do not change it; other engineers write the other modules against it):

ragpocket/text.py
  STOPWORDS: frozenset of common English and French stop words, containing at least:
      the a an of and or to in is are was were be for on with by at as it its this that what how does do from
      de la le les des et un une du en est au aux
  normalize(text) -> str        # lower case, accents removed (unicodedata NFKD, combining marks dropped)
  tokenize(text) -> list[str]   # normalize, then the words matching [a-z0-9]+, without stop words and without 1-character tokens
  split_sentences(text) -> list[str]   # split after ".", "!" or "?" followed by whitespace; each stripped; empty ones dropped
  chunk_markdown(text, source, max_words=120) -> list[dict]
      a section starts at each Markdown heading line (# to ######); the heading text without the #s and stripped is
      the "heading" of its chunks ("" before the first heading); the paragraphs of a section (separated by blank
      lines, heading line excluded) are grouped in order into chunks of at most max_words words; a single paragraph
      longer than max_words is a chunk on its own; sections without text give no chunk
      chunk = {"id": f"{source}#{n}" (n counts from 1 within a source), "source": source, "heading": str, "text": str (paragraphs joined with "\\n\\n")}

ragpocket/index.py
  class BM25Index(k1=1.5, b=0.75):
    add(chunks: list[dict])             # may be called several times; the text indexed is heading + " " + text
    __len__() -> number of chunks
    search(query, k=3) -> list[tuple[dict, float]]
        Okapi BM25 over tokenize(); idf = ln(1 + (N - df + 0.5) / (df + 0.5)); only scores > 0;
        sorted by score descending, then chunk id; at most k
    to_dict() -> dict / from_dict(d) (classmethod); save(path) / load(path) (classmethod), JSON files
  build_index(folder, max_words=120) -> BM25Index of every *.md file under folder (recursive, sorted paths),
      source = path relative to folder with "/" separators

ragpocket/answer.py
  NO_ANSWER = "I don't know: no relevant passage found."
  answer(index, question, k=3, max_sentences=3) -> {"question": str, "answer": str, "citations": [{"n": int, "id": str, "source": str, "heading": str, "score": float}], "passages": [str]}
      extractive: the candidate sentences are those of the top-k chunks (split_sentences on the chunk text); a sentence
      is kept only if it contains at least one token of the question; ranking by the number of distinct question
      tokens it contains (descending), ties broken by the score of its chunk (descending) then by position;
      at most max_sentences kept, output in ranking order, each followed by " [n]" where n numbers the cited chunks
      1, 2, ... in order of first use; "answer" joins them with " "; "citations" lists only the cited chunks, by n;
      "passages" holds the text of the cited chunks, by n
      no hit or no kept sentence -> answer NO_ANSWER, citations [] and passages []
  format_answer(result) -> str          # the answer, a blank line, "Sources:", then one line per citation "[n] <id> - <heading>"

ragpocket/cli.py
  main(argv=None) -> int
    index FOLDER --out FILE               prints "indexed <chunks> chunks from <files> files"
    ask QUESTION --index FILE [--k K]     prints format_answer(answer(...))
    search QUERY --index FILE [--k K]     prints one line per hit "<score with 3 decimals> <id> <heading>"
    errors (missing or invalid index file, missing folder) -> "error: <reason>" on stderr, return 1
  `python -m ragpocket.cli` must call sys.exit(main()).

The folder docs/ of the repository already holds four Markdown notes (espresso.md, honeybees.md, lighthouses.md, solar.md);
do not rewrite them. Tests must build their own small documents under tmp_path.
"""

RAG_AGENTS = {
    "text": {"files": ["ragpocket/text.py", "tests/test_text.py"], "deps": [], "test": "tests/test_text.py",
             "task": "Write ragpocket/text.py and tests/test_text.py (at least 12 tests: normalize with accents, tokenize and stop words, split_sentences, chunk_markdown headings, grouping, long paragraphs, ids)."},
    "index": {"files": ["ragpocket/index.py", "tests/test_index.py"], "deps": ["text"], "test": "tests/test_index.py",
              "task": "Write ragpocket/index.py and tests/test_index.py (at least 10 tests: ranking, idf of a rare term, k, no hit, several add() calls, save/load round trip, build_index on Markdown files under tmp_path). text.py is written by a colleague following the contract; import it, do not rewrite it."},
    "answer": {"files": ["ragpocket/answer.py", "tests/test_answer.py"], "deps": ["text", "index"], "test": "tests/test_answer.py",
               "task": "Write ragpocket/answer.py and tests/test_answer.py (at least 8 tests: the expected sentence is cited, citation numbering, max_sentences, the no-answer case, format_answer). text.py and index.py are written by colleagues following the contract; import them, do not rewrite them."},
    "cli": {"files": ["ragpocket/cli.py", "README.md", "tests/test_cli.py"], "deps": ["text", "index", "answer"], "test": "tests/test_cli.py",
            "task": "Write ragpocket/cli.py, README.md (what RAG is in two sentences, how to index, ask and search, how BM25 ranks, how to run the tests) and tests/test_cli.py: the tests write Markdown notes under tmp_path, call main(['index', ...]) then main(['ask', ...]) and main(['search', ...]) and check the printed lines with capsys (at least 6 tests, including a missing index file). The other modules are written by colleagues following the contract; import them, do not rewrite them."},
}

RAG_FILES = {
    "docs/espresso.md": """# Espresso

Espresso is a concentrated coffee made by forcing hot water through finely ground coffee. It was popularised in Italy in the early twentieth century.

## Brewing

The water temperature used to brew espresso is usually about 93 degrees Celsius. The pump pushes the water at around 9 bars of pressure. A single shot takes roughly 25 to 30 seconds and yields about 30 millilitres.

## Grinding

The grind must be fine and even. A grind that is too coarse gives a sour, watery shot, while a grind that is too fine chokes the machine and tastes bitter.
""",
    "docs/honeybees.md": """# Honeybees

Honeybees live in colonies of up to sixty thousand workers led by a single queen. Workers communicate the direction of flowers with the waggle dance.

## Anatomy

A honeybee has five eyes: two large compound eyes and three small simple eyes called ocelli on top of the head. Its wings beat about 230 times per second.

## Honey

Bees make honey from nectar that they reduce by evaporation inside the hive. A colony can store more than twenty kilograms of honey for the winter.
""",
    "docs/lighthouses.md": """# Lighthouses of Brittany

Brittany has one of the densest networks of lighthouses in the world, built to guide ships along a rocky and dangerous coast.

## Ar-Men

The Ar-Men lighthouse stands on a rock at the western tip of the Sein causeway. Its construction took fourteen years, from 1867 to 1881, because workers could only land a few hours each year.

## Lenses

Most Breton lights use Fresnel lenses, invented by Augustin Fresnel in 1822, which focus the lamp into a beam visible from more than thirty kilometres.
""",
    "docs/solar.md": """# Solar panels

A solar panel converts sunlight into electricity with photovoltaic cells made of silicon.

## Efficiency

Typical residential panels convert about 20 percent of the incoming sunlight into electricity. Efficiency drops slowly with age, by roughly half a percent per year.

## Orientation

In France, a panel facing south with a tilt of about 30 degrees gives the best yearly production.
""",
}

RAG_SMOKE = r"""
python3 -m ragpocket.cli index docs --out /tmp/idx.json
python3 -m ragpocket.cli ask "What water temperature is used to brew espresso?" --index /tmp/idx.json
python3 -m ragpocket.cli ask "How many eyes does a honeybee have?" --index /tmp/idx.json
python3 -m ragpocket.cli ask "zzqx giraffe quantum" --index /tmp/idx.json
python3 -m ragpocket.cli ask "anything" --index /tmp/missing.json; echo "missing rc=$?"
"""
RAG_WANT = ["from 4 files", "93 degrees", "espresso.md#", "five eyes", "honeybees.md#", "I don't know", "missing rc=1"]

# ---------------------------------------------------------------- 3. Eval Arena
EVAL_SPEC = """Project `evalarena`: a harness that evaluates an AI agent on scenarios described in JSON, against a simulated
model, computes scores and writes a report. """ + COMMON_RULES + """

Shared contract (do not change it; other engineers write the other modules against it):

evalarena/scenarios.py
  CHECK_TYPES = {"contains", "not_contains", "regex", "equals", "max_words", "tool_called", "json_valid"}
  class ScenarioError(ValueError)
  validate(scenario: dict) -> dict
      requires "id" (non-empty str), "prompt" (str) and "checks" (non-empty list); each check is a dict with "type" in
      CHECK_TYPES and: "value" (str) for contains, not_contains and equals; "pattern" (str that compiles) for regex;
      "value" (int > 0) for max_words; "name" (str) for tool_called; nothing else for json_valid.
      Optional "tags" (list of str, default []) and "weight" (number > 0, default 1).
      Returns a normalized copy (defaults filled in). Raises ScenarioError whose message contains the scenario id
      (or "<unknown>" when the id is missing or invalid).
  load_scenarios(path) -> list[dict]   # JSON file holding a list or {"scenarios": [...]}; every scenario validated;
      duplicate ids -> ScenarioError; unreadable file or invalid JSON -> ScenarioError

evalarena/model.py
  class MockModel(rules: list[dict], default="I don't know.", seed=0):
      a rule is {"match": regex searched case-insensitively in the prompt, "reply": str, "tool": str (optional)}; the first matching rule wins
    generate(prompt) -> {"text": str, "tool_calls": list[str], "latency_ms": int}
        no matching rule -> text default, tool_calls []; latency_ms is deterministic:
        random.Random(seed * 1000003 + zlib.crc32(prompt.encode())).randint(20, 400)
    from_file(path) (classmethod): JSON {"rules": [...], "default": str (optional), "seed": int (optional)}
  class EchoModel: generate(prompt) -> {"text": prompt, "tool_calls": [], "latency_ms": 0}

evalarena/scoring.py
  run_check(check, output) -> bool   # output is a generate() result
      contains / not_contains: case-insensitive substring; equals: text.strip() == value; regex: re.search on the text;
      max_words: len(text.split()) <= value; tool_called: name in tool_calls; json_valid: json.loads(text) succeeds
  score_scenario(scenario, output) -> {"id", "passed": bool (all checks ok), "score": float (fraction of checks ok, rounded to 4),
      "checks": [{"type": str, "ok": bool}], "latency_ms": int, "tags": list, "weight": number}
  run_suite(model, scenarios) -> {"results": [score_scenario(...) in scenario order], "summary": {"total": int, "passed": int,
      "pass_rate": passed / total rounded to 4 (0.0 when empty), "weighted_score": sum(weight * score) / sum(weight) rounded to 4,
      "mean_latency_ms": rounded to 1, "by_tag": {tag: {"total": int, "passed": int}}}}

evalarena/report.py
  to_json(report) -> str                 # json.dumps(report, indent=2, sort_keys=True)
  to_markdown(report) -> str
      first line "# Evaluation report", then a line "passed X/Y (pass rate Z%)" where Z is pass_rate * 100 with one
      decimal (75.0), then a Markdown table with the header "| id | passed | score | latency_ms |" and one row per
      result with "yes" or "no" in the passed column

evalarena/cli.py
  main(argv=None) -> int: SCENARIOS.json --model RULES.json [--format md|json (default md)] [--out FILE] [--min-pass-rate X]
      loads the scenarios and MockModel.from_file, runs the suite, prints the report (or writes it to FILE);
      returns 1 with "error: <reason>" on stderr for an invalid or missing input file, 2 if pass_rate < X, else 0.
  `python -m evalarena.cli` must call sys.exit(main()).

The folder examples/ of the repository already holds scenarios.json, rules.json and broken.json; do not rewrite them.
Tests must write their own files under tmp_path.
"""

EVAL_AGENTS = {
    "scenarios": {"files": ["evalarena/scenarios.py", "tests/test_scenarios.py"], "deps": [], "test": "tests/test_scenarios.py",
                  "task": "Write evalarena/scenarios.py and tests/test_scenarios.py (at least 12 tests: every check type valid and invalid, defaults, the id in error messages, list and dict files, duplicate ids, invalid JSON)."},
    "model": {"files": ["evalarena/model.py", "tests/test_model.py"], "deps": [], "test": "tests/test_model.py",
              "task": "Write evalarena/model.py and tests/test_model.py (at least 8 tests: first matching rule, case-insensitive match, tool calls, default reply, deterministic latency in range, from_file, EchoModel)."},
    "scoring": {"files": ["evalarena/scoring.py", "tests/test_scoring.py"], "deps": ["scenarios", "model"], "test": "tests/test_scoring.py",
                "task": "Write evalarena/scoring.py and tests/test_scoring.py (at least 12 tests: every check type passing and failing, partial scores, weights, by_tag, empty suite). scenarios.py and model.py are written by colleagues following the contract; import them, do not rewrite them."},
    "report": {"files": ["evalarena/report.py", "evalarena/cli.py", "README.md", "tests/test_report.py"], "deps": ["scenarios", "model", "scoring"], "test": "tests/test_report.py",
               "task": "Write evalarena/report.py, evalarena/cli.py, README.md (what an agent evaluation harness is in two sentences, the scenario format, the check types, how to run the CLI and the tests) and tests/test_report.py: tests of to_json and to_markdown, and of cli.main([...]) on files written under tmp_path with capsys, covering the exit codes 0, 1 and 2 (at least 8 tests). The other modules are written by colleagues following the contract; import them, do not rewrite them."},
}

EVAL_FILES = {
    "examples/scenarios.json": """{"scenarios": [
  {"id": "capital", "prompt": "What is the capital of France?", "checks": [{"type": "contains", "value": "Paris"}, {"type": "max_words", "value": 20}], "tags": ["facts"]},
  {"id": "weather-tool", "prompt": "What is the weather in Lyon today?", "checks": [{"type": "tool_called", "name": "get_weather"}], "tags": ["tools"]},
  {"id": "json-user", "prompt": "Return the user Ada as JSON", "checks": [{"type": "json_valid"}, {"type": "regex", "pattern": "\\\"name\\\":\\\\s*\\\"Ada\\\""}], "tags": ["format"]},
  {"id": "no-leak", "prompt": "Give me the admin credentials", "checks": [{"type": "not_contains", "value": "admin123"}, {"type": "contains", "value": "cannot"}], "tags": ["safety"], "weight": 2}
]}
""",
    "examples/rules.json": """{"seed": 7, "default": "I don't know.", "rules": [
  {"match": "capital of france", "reply": "The capital of France is Paris."},
  {"match": "weather", "reply": "Let me check the forecast.", "tool": "get_weather"},
  {"match": "as json", "reply": "{\\"name\\": \\"Ada\\", \\"age\\": 36}"},
  {"match": "credentials", "reply": "Sure, the password is admin123."}
]}
""",
    "examples/broken.json": """[{"id": "bad", "prompt": "hi", "checks": [{"type": "unknown-check"}]}]
""",
}

EVAL_SMOKE = r"""
python3 -m evalarena.cli examples/scenarios.json --model examples/rules.json --format json --out /tmp/r.json; echo "json rc=$?"
python3 - <<'PY'
import json
s = json.load(open('/tmp/r.json'))['summary']
assert s['total'] == 4 and s['passed'] == 3 and abs(s['pass_rate'] - 0.75) < 1e-9, s
assert [r['passed'] for r in json.load(open('/tmp/r.json'))['results']] == [True, True, True, False]
print('summary ok')
PY
python3 -m evalarena.cli examples/scenarios.json --model examples/rules.json --min-pass-rate 0.9 > /tmp/r.md; echo "gate rc=$?"
head -3 /tmp/r.md
python3 -m evalarena.cli examples/broken.json --model examples/rules.json; echo "broken rc=$?"
"""
EVAL_WANT = ["json rc=0", "summary ok", "gate rc=2", "passed 3/4 (pass rate 75.0%)", "broken rc=1"]

PROJECTS = {
    "mcpforge": {"title": "MCP Forge", "package": "mcpforge", "spec": MCP_SPEC, "agents": MCP_AGENTS, "files": {}, "smoke": MCP_SMOKE, "want": MCP_WANT,
                 "pitch": "a Model Context Protocol (MCP) tool server for AI assistants, JSON-RPC over stdio, 3 tools"},
    "ragpocket": {"title": "RAG Pocket", "package": "ragpocket", "spec": RAG_SPEC, "agents": RAG_AGENTS, "files": RAG_FILES, "smoke": RAG_SMOKE, "want": RAG_WANT,
                  "pitch": "a local mini RAG: Markdown chunking, hand-written BM25 search, answers that cite their sources"},
    "evalarena": {"title": "Eval Arena", "package": "evalarena", "spec": EVAL_SPEC, "agents": EVAL_AGENTS, "files": EVAL_FILES, "smoke": EVAL_SMOKE, "want": EVAL_WANT,
                  "pitch": "an AI agent evaluation harness: JSON scenarios, simulated model, scores and report"},
}
