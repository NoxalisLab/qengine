#!/usr/bin/env python3
"""Per-token fidelity of one engine against another on fixed texts (teacher forcing).

  quality_probe.py capture URL MODEL OUT.json      next-token distribution at every position of each text
  quality_probe.py compare REF.json OTHER.json      how far OTHER is from REF

Free generations cannot be compared character by character: two runs of the same weights already part ways
on a near-tie. Here every engine reads the same tokens, so each position is an independent measurement of
the same prediction. Reported for OTHER against REF:
  - top-1 agreement: share of positions where both engines rank the same token first;
  - decisive disagreements: positions where they differ although REF preferred its token by more than
    0.5 nat (a factor 1.65 in probability); the others are near-ties that rounding alone can flip;
  - mean and worst absolute difference of the log-probability given to the actual next token;
  - perplexity of each engine on the texts.
"""
import json
import math
import sys
import urllib.request

TOP = 5

TEXTS = {
    "fr-prose": (
        "La Bretagne, avec ses deux mille sept cents kilomètres de côtes, a toujours entretenu un rapport ambigu "
        "avec la mer. Les pêcheurs de Douarnenez partaient avant l'aube sur des chaloupes non pontées, et les "
        "femmes attendaient leur retour sur les quais, comptant les voiles une à une. Au dix-neuvième siècle, la "
        "sardine fit la fortune de la ville : plus de vingt conserveries employaient des milliers d'ouvrières, "
        "les Penn Sardin, dont la grève de 1924 reste un épisode marquant de l'histoire sociale française. "
        "Aujourd'hui le port accueille surtout des plaisanciers, mais le musée du bateau conserve une collection "
        "de coques traditionnelles venues de toute l'Europe, et chaque été les fêtes maritimes rassemblent des "
        "centaines de vieux gréements dans la baie. Le phare de l'île Tristan, visible depuis la plage des Dames, "
        "rappelle que ces eaux sont parmi les plus dangereuses du littoral atlantique."
    ),
    "en-tech": (
        "A write-ahead log guarantees durability by recording every change before it is applied to the data "
        "files. When a transaction commits, the database appends a commit record to the log and forces it to "
        "stable storage with fsync; only then does it acknowledge the client. Data pages may be written later, "
        "in any order, because after a crash the recovery procedure replays the log from the last checkpoint and "
        "reapplies every committed change that did not reach the data files. Checkpoints bound the amount of log "
        "that must be replayed: the database periodically flushes all dirty pages and records the position up to "
        "which the log is no longer needed. Group commit reduces the cost of fsync by letting several "
        "transactions share a single flush, which trades a few milliseconds of latency for a large gain in "
        "throughput on spinning disks and a smaller one on flash."
    ),
    "python": (
        "import heapq\n"
        "from dataclasses import dataclass, field\n\n\n"
        "@dataclass(order=True)\n"
        "class Task:\n"
        "    priority: int\n"
        "    name: str = field(compare=False)\n"
        "    done: bool = field(default=False, compare=False)\n\n\n"
        "class Scheduler:\n"
        "    def __init__(self):\n"
        "        self._heap = []\n"
        "        self._by_name = {}\n\n"
        "    def add(self, name, priority):\n"
        "        if name in self._by_name:\n"
        "            raise ValueError(f\"duplicate task: {name}\")\n"
        "        task = Task(priority, name)\n"
        "        self._by_name[name] = task\n"
        "        heapq.heappush(self._heap, task)\n\n"
        "    def cancel(self, name):\n"
        "        task = self._by_name.pop(name)\n"
        "        task.done = True\n\n"
        "    def pop(self):\n"
        "        while self._heap:\n"
        "            task = heapq.heappop(self._heap)\n"
        "            if not task.done:\n"
        "                del self._by_name[task.name]\n"
        "                return task\n"
        "        raise IndexError(\"pop from an empty scheduler\")\n"
    ),
    "sql-json": (
        "SELECT c.customer_id, c.name, COUNT(o.order_id) AS orders, SUM(o.total_amount) AS revenue\n"
        "FROM customers AS c\n"
        "LEFT JOIN orders AS o ON o.customer_id = c.customer_id AND o.created_at >= DATE '2024-01-01'\n"
        "WHERE c.country = 'FR'\n"
        "GROUP BY c.customer_id, c.name\n"
        "HAVING SUM(o.total_amount) > 1000\n"
        "ORDER BY revenue DESC\n"
        "LIMIT 20;\n\n"
        "{\"customer_id\": 4812, \"name\": \"Atelier Morvan\", \"orders\": 17, \"revenue\": 23840.5, "
        "\"contacts\": [{\"type\": \"email\", \"value\": \"contact@atelier-morvan.example\"}, "
        "{\"type\": \"phone\", \"value\": \"+33 2 98 00 00 00\"}], \"active\": true, \"tags\": [\"b2b\", \"bretagne\"]}\n"
    ),
    "math": (
        "Let n be a positive integer and suppose that 2^n - 1 is prime. We claim that n itself must be prime. "
        "Indeed, if n = ab with a > 1 and b > 1, then 2^n - 1 = (2^a)^b - 1 is divisible by 2^a - 1, because "
        "x^b - 1 = (x - 1)(x^(b-1) + x^(b-2) + ... + x + 1) for every integer x. Since a > 1 we have "
        "2^a - 1 > 1, and since b > 1 we have 2^a - 1 < 2^n - 1, so 2^n - 1 has a proper divisor and is not "
        "prime, a contradiction. The converse is false: 2^11 - 1 = 2047 = 23 * 89 although 11 is prime. "
        "Primes of the form 2^p - 1 are called Mersenne primes; the first few correspond to p = 2, 3, 5, 7, 13, "
        "17, 19 and 31."
    ),
    "fr-admin": (
        "Objet : mise en demeure avant résiliation du contrat de maintenance n° 2023-117. Madame, Monsieur, par "
        "contrat signé le 14 mars 2023, votre société s'est engagée à assurer la maintenance préventive et "
        "corrective de notre installation de climatisation, avec un délai d'intervention de quatre heures ouvrées "
        "en cas de panne bloquante. Or nous constatons que les trois dernières demandes d'intervention, en date "
        "des 2, 9 et 21 octobre, sont restées sans réponse pendant plus de quarante-huit heures, ce qui a entraîné "
        "l'arrêt de notre salle serveur à deux reprises. En application de l'article 9 du contrat, nous vous "
        "mettons en demeure de remédier à ces manquements sous quinze jours à compter de la réception de la "
        "présente. À défaut, nous serons contraints de prononcer la résiliation du contrat à vos torts exclusifs "
        "et de solliciter la réparation du préjudice subi."
    ),
    "en-dialogue": (
        "\"You said the shipment would clear customs on Tuesday,\" Maria said, not looking up from the manifest. "
        "\"It did clear,\" Jonas answered. \"What didn't clear was the second container, the one nobody told me "
        "about until this morning.\" She put the pen down. \"There is no second container on this paperwork.\" "
        "\"Exactly my point.\" He pulled a folded sheet from his jacket and slid it across the desk. \"Same "
        "consignee, same vessel, different bill of lading. Somebody split the order after it left Rotterdam.\" "
        "Maria read the sheet twice. Outside, a forklift reversed with its steady, irritating beep. \"If the "
        "inspector opens that box before we know what's in it,\" she said slowly, \"we are both going to have a "
        "very long week.\" Jonas shrugged. \"Then we had better find out first.\""
    ),
    "shell-config": (
        "#!/usr/bin/env bash\nset -euo pipefail\n\n"
        "BACKUP_DIR=/srv/backup/$(date +%F)\nRETENTION_DAYS=14\n\n"
        "mkdir -p \"$BACKUP_DIR\"\n"
        "for db in $(psql -At -c \"SELECT datname FROM pg_database WHERE NOT datistemplate\"); do\n"
        "    echo \"dumping $db\"\n"
        "    pg_dump --format=custom --file=\"$BACKUP_DIR/$db.dump\" \"$db\"\n"
        "done\n\n"
        "find /srv/backup -mindepth 1 -maxdepth 1 -type d -mtime +\"$RETENTION_DAYS\" -exec rm -rf {} +\n\n"
        "server {\n    listen 443 ssl http2;\n    server_name app.example.org;\n"
        "    ssl_certificate /etc/letsencrypt/live/app.example.org/fullchain.pem;\n"
        "    ssl_certificate_key /etc/letsencrypt/live/app.example.org/privkey.pem;\n"
        "    location / {\n        proxy_pass http://127.0.0.1:8080;\n"
        "        proxy_set_header Host $host;\n        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n"
        "    }\n}\n"
    ),
}


def capture(url, model, out):
    res = {}
    for name, text in TEXTS.items():
        body = json.dumps({"model": model, "prompt": text, "max_tokens": 1, "temperature": 0,
                           "prompt_logprobs": TOP}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/v1/completions", body, {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=600))
        rows = []
        for pos in r["choices"][0]["prompt_logprobs"]:
            if pos is None:
                continue
            ranked = sorted(pos.items(), key=lambda kv: kv[1]["rank"])
            actual = next((k for k, v in pos.items() if v["rank"] > TOP), None)
            if actual is None:
                # The actual token is inside the top list: the engine returns it once, without a marker.
                # It is the first key of the mapping as sent by the server.
                actual = next(iter(pos))
            rows.append({"actual": actual, "lp": pos[actual]["logprob"],
                         "top": [[k, v["logprob"]] for k, v in ranked[:2]]})
        res[name] = rows
        print(f"{name:12s} {len(rows)} positions")
    json.dump(res, open(out, "w"))


def compare(ref_path, other_path):
    ref, other = json.load(open(ref_path)), json.load(open(other_path))
    tot = {"n": 0, "agree": 0, "decisive": 0, "dlp": 0.0, "worst": 0.0, "nll_r": 0.0, "nll_o": 0.0}
    print(f"{'text':12s} {'positions':>9s} {'top-1 agree':>12s} {'decisive':>9s} {'mean |dlp|':>11s} {'worst':>7s} {'ppl ref':>8s} {'ppl other':>10s}")
    for name, rows in ref.items():
        o = other[name]
        assert len(o) == len(rows) and all(a["actual"] == b["actual"] for a, b in zip(rows, o)), name
        n = len(rows)
        agree = sum(a["top"][0][0] == b["top"][0][0] for a, b in zip(rows, o))
        decisive = sum(a["top"][0][0] != b["top"][0][0] and a["top"][0][1] - a["top"][1][1] > 0.5 for a, b in zip(rows, o))
        d = [abs(a["lp"] - b["lp"]) for a, b in zip(rows, o)]
        nr, no = -sum(a["lp"] for a in rows), -sum(b["lp"] for b in o)
        print(f"{name:12s} {n:9d} {100 * agree / n:11.2f}% {decisive:9d} {sum(d) / n:11.4f} {max(d):7.3f} {math.exp(nr / n):8.3f} {math.exp(no / n):10.3f}")
        tot["n"] += n; tot["agree"] += agree; tot["decisive"] += decisive
        tot["dlp"] += sum(d); tot["worst"] = max(tot["worst"], max(d)); tot["nll_r"] += nr; tot["nll_o"] += no
    n = tot["n"]
    print(f"{'ALL':12s} {n:9d} {100 * tot['agree'] / n:11.2f}% {tot['decisive']:9d} {tot['dlp'] / n:11.4f} {tot['worst']:7.3f} "
          f"{math.exp(tot['nll_r'] / n):8.3f} {math.exp(tot['nll_o'] / n):10.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(*sys.argv[2:5])
    else:
        compare(*sys.argv[2:4])
