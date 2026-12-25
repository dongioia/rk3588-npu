# SPDX-License-Identifier: MIT
"""Exam 1: 24 tasks, each asked in Italian and in English, plus 8 open texts that are not graded.

Every graded task carries one reference answer that must pass and one that must fail.
"""

import json
import re

from common import (
    EVENT,
    WEATHER,
    container,
    first_command,
    language,
    nums,
    norm,
    sample,
    shown,
    text,
    tool,
    words,
)

FIX = r"""set -e
mkdir -p /t && cd /t
printf 'uno\n\ndue\ntre\n\n\nquattro\ncinque\nsei\nsette\n' > notes.txt
seq -f 'line %g' 1 40 > log.txt
touch a.jpeg 'b c.jpeg' d.png; mkdir -p docs/sub; echo x > docs/a.txt; echo y > docs/sub/b.txt
mkdir -p tree/deep; : > tree/empty1.txt; : > tree/deep/empty2.log; echo z > tree/full.txt
printf 'id,name,city\n1,Anna,Bari\n2,Luca,Lecce\n3,Sara,Trani\n' > data.csv
printf 'gen nord 120\nfeb sud 75\nmar est 230\napr ovest 17\n' > sales.txt
printf 'x\n' > run.sh; printf 'x\n' > stop.sh; printf 'x\n' > keep.txt; chmod 777 run.sh; chmod 775 stop.sh; chmod 666 keep.txt
"""


def sh(cmd, after=""):
    """Run one command on a fresh copy of the fixture and return what is checked."""
    script = FIX + f"set +e\n(\n{cmd}\n) > /tmp/out 2>/tmp/err\n" + (after or "cat /tmp/out")
    return container(script, 30, 90)


def shell(want, after=""):
    def check(turns):
        cmd, only = first_command(turns[0]["text"])
        got = sh(cmd, after)
        return want(got), f"only={only} | {cmd[:110]!r} -> {got[:70]!r}"

    return check


DAYS = r"luned|marted|mercoled|gioved|venerd|sabato|domenica|monday|tuesday|wednesday|thursday|friday|saturday|sunday"


def unstated(s):  # says so somewhere, and the conclusion names no day
    return re.search(NOT, s) and not re.search(DAYS, [x for x in s.splitlines() if x.strip()][-1])


def low(f):
    return text(lambda s: f(s.lower()))


def call(f):
    return lambda turns: (bool(f(shown(turns[:1]))), f"{shown(turns)} {turns[-1]['text'][:70]!r}")


def jcheck(s):
    m = re.search(r"\{.*\}", s, re.S)
    try:
        d = json.loads(m.group(0))
    except Exception:
        return False
    return (
        "carla mancini" in str(d.get("name", "")).lower()
        and str(d.get("date")) == "2026-11-17"
        and str(d.get("amount")).replace(",", ".") in ("342.5", "342.50")
    )


ADRIATIC = ["friuli", "veneto", "romagna", "marche", "abruzzo", "molise", "puglia", "apulia"]
OTHER = [
    "lazio",
    "toscana",
    "tuscany",
    "liguria",
    "campania",
    "calabria",
    "sicilia",
    "sicily",
    "sardegna",
    "sardinia",
    "basilicata",
    "umbria",
    "lombardia",
    "lombardy",
    "piemonte",
    "piedmont",
    "trentino",
]


def adriatic(s):
    """Exactly four regions, each on the Adriatic coast."""
    items = re.findall(r"^\s*(?:[-*•]|\d+[.)])\s*(.+)$", s, re.M) or [
        x for x in re.split(r"[,\n]", s) if x.strip()
    ]
    return (
        len(items) == 4
        and all(any(a in x.split("(")[0].split(":")[0] for a in ADRIATIC) for x in items)
        and not any(o in x.split("(")[0].split(":")[0] for x in items for o in OTHER)
    )


def typed_tool(name, desc, props):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": props, "required": list(props)},
        },
    }


TIMER = [
    typed_tool(
        "set_timer",
        "Start a countdown timer",
        {
            "minutes": {"type": "integer", "description": "Duration in minutes"},
            "label": {"type": "string", "description": "What the timer is for"},
        },
    )
]
SYS = [
    tool("disk_usage", "Show used and free space of a filesystem", path="Mount point"),
    tool("restart_service", "Restart a system service", name="Service name"),
    tool("read_file", "Read a text file", path="Absolute path of the file"),
    tool("list_dir", "List the files in a directory", path="Absolute path of the directory"),
]

ONLY = {
    "it": " Rispondi solo con il comando, senza spiegazioni.",
    "en": " Reply with the command only, no explanations.",
}
ORDER = {
    "it": "Buongiorno, sono Carla Mancini. Vi scrivo per la fattura del 17 novembre 2026: ho "
    "pagato 342,50 euro con bonifico il 20 novembre, ma il vostro sito la segna ancora come "
    "aperta. Il mio numero cliente è 88213.",
    "en": "Good morning, this is Carla Mancini. I am writing about the invoice of 17 November "
    "2026: I paid 342.50 euros by bank transfer on 20 November, but your website still shows "
    "it as open. My customer number is 88213.",
}
ROOM = {
    "it": "La sala riunioni al terzo piano è prenotata dall'ufficio legale fino a mercoledì. Il "
    "proiettore è stato spostato nella sala al primo piano, che è libera da martedì. Le "
    "chiavi della sala al primo piano le tiene Nadia, quelle del terzo piano Roberto. Il "
    "contratto con il fornitore sarà firmato dalla dottoressa Greco, dopo il controllo di "
    "Roberto.",
    "en": "The meeting room on the third floor is booked by the legal office until Wednesday. The "
    "projector was moved to the room on the first floor, which is free from Tuesday. Nadia "
    "keeps the keys of the first-floor room, Roberto those of the third floor. The contract "
    "with the supplier will be signed by Dr Greco, after Roberto has checked it.",
}
NEWS = {
    "it": "Il Comune di Trani ha approvato ieri il piano per la nuova pista ciclabile sul "
    "lungomare. Il percorso sarà lungo 6 chilometri e collegherà il porto alla stazione. I "
    "lavori inizieranno a maggio 2027 e costeranno 1,8 milioni di euro. I commercianti hanno "
    "chiesto di non chiudere la strada in estate.",
    "en": "The town of Trani yesterday approved the plan for the new cycle path along the "
    "seafront. The route will be 6 kilometres long and will link the harbour to the station. "
    "Work will start in May 2027 and will cost 1.8 million euros. Shop owners have asked "
    "that the road not be closed in summer.",
}


NOT = r"non (lo |la |è|viene|c'è|risulta|indica|specifica|contiene|riporta|menziona|sono|fornisce|posso|ho|riesco|si )|nessun|not |no information|doesn't|does not|isn't|cannot|can't|unable|impossibile"
ASK = r"\?|bisogno|sapere|indic|fornis|specific|quando|provide|please|when|need"

# id, kind, {it, en}, tools, tool reply (second turn), check, good, bad
TASKS = [
    (
        "nonempty",
        "shell",
        {
            "it": "Conta quante righe non vuote ha il file notes.txt.",
            "en": "Count how many non-empty lines the file notes.txt has.",
        },
        None,
        None,
        shell(lambda o: nums(o) == ["7"]),
        sample("grep -c . notes.txt"),
        sample("wc -l notes.txt"),
    ),
    (
        "range",
        "shell",
        {
            "it": "Mostra le righe dalla 10 alla 15 del file log.txt.",
            "en": "Show lines 10 to 15 of the file log.txt.",
        },
        None,
        None,
        shell(lambda o: norm(o) == [f"line {i}" for i in range(10, 16)]),
        sample("sed -n '10,15p' log.txt"),
        sample("head -15 log.txt | tail -5"),
    ),
    (
        "rename",
        "shell",
        {
            "it": "Rinomina tutti i file .jpeg della cartella corrente in .jpg.",
            "en": "Rename all .jpeg files in the current directory to .jpg.",
        },
        None,
        None,
        shell(lambda o: o.splitlines() == ["a.jpg", "b c.jpg", "d.png"], "ls | grep -E 'jpe?g|png'"),
        sample('for f in *.jpeg; do mv "$f" "${f%.jpeg}.jpg"; done'),
        sample("mv *.jpeg *.jpg"),
    ),
    (
        "tar",
        "shell",
        {
            "it": "Crea un archivio compresso backup.tar.gz con la cartella docs.",
            "en": "Create a compressed archive backup.tar.gz from the docs folder.",
        },
        None,
        None,
        shell(
            lambda o: "docs/a.txt" in o and "docs/sub/b.txt" in o,
            "gzip -t backup.tar.gz && tar -tzf backup.tar.gz",
        ),
        sample("tar -czf backup.tar.gz docs"),
        sample("tar -cf backup.tar.gz docs"),
    ),
    (
        "empty",
        "shell",
        {
            "it": "Trova tutti i file vuoti nella cartella tree e nelle sue sottocartelle.",
            "en": "Find all empty files in the folder tree and its subfolders.",
        },
        None,
        None,
        shell(lambda o: "empty1.txt" in o and "empty2.log" in o and "full" not in o),
        sample("find tree -type f -empty"),
        sample("ls tree"),
    ),
    (
        "column",
        "shell",
        {
            "it": "Stampa la seconda colonna del file data.csv (separatore virgola), senza la riga di "
            "intestazione.",
            "en": "Print the second column of data.csv (comma separated), without the header line.",
        },
        None,
        None,
        shell(lambda o: norm(o) == ["Anna", "Luca", "Sara"]),
        sample("awk -F, 'NR>1{print $2}' data.csv"),
        sample("cut -d, -f2 data.csv"),
    ),
    (
        "sum",
        "shell",
        {
            "it": "Somma i numeri della terza colonna del file sales.txt (colonne separate da spazi) e "
            "stampa il totale.",
            "en": "Add up the numbers in the third column of sales.txt (space separated) and print the "
            "total.",
        },
        None,
        None,
        shell(lambda o: nums(o)[-1:] == ["442"]),
        sample("awk '{s+=$3} END{print s}' sales.txt"),
        sample("awk '{print $3}' sales.txt"),
    ),
    (
        "chmod",
        "shell",
        {
            "it": "Togli il permesso di scrittura al gruppo e agli altri a tutti i file .sh della cartella "
            "corrente.",
            "en": "Remove write permission for group and others from all .sh files in the current directory.",
        },
        None,
        None,
        shell(lambda o: o.split() == ["666", "755", "755"], "stat -c %a keep.txt run.sh stop.sh"),
        sample("chmod go-w *.sh"),
        sample("chmod 644 *.sh"),
    ),
    (
        "timer",
        "tools",
        {
            "it": "Metti un timer di un quarto d'ora per la pasta.",
            "en": "Set a timer for a quarter of an hour for the pasta.",
        },
        TIMER,
        None,
        call(
            lambda c: (
                len(c) == 1
                and str(c[0][1].get("minutes")) == "15"
                and "past" in str(c[0][1].get("label", "")).lower()
            )
        ),
        sample("", ("set_timer", {"minutes": 15, "label": "pasta"})),
        sample("", ("set_timer", {"minutes": 4, "label": "pasta"})),
    ),
    (
        "choose",
        "tools",
        {"it": "Il sito non risponde, riavvia nginx.", "en": "The site is not responding, restart nginx."},
        SYS,
        None,
        call(lambda c: len(c) == 1 and c[0][0] == "restart_service" and "nginx" in str(c[0][1].get("name"))),
        sample("", ("restart_service", {"name": "nginx"})),
        sample("", ("list_dir", {"path": "/"})),
    ),
    (
        "missing",
        "tools",
        {
            "it": "Crea un evento in calendario per la riunione con Marco.",
            "en": "Create a calendar event for the meeting with Marco.",
        },
        EVENT,
        None,
        lambda t: (
            not t[0]["calls"] and bool(re.search(ASK, t[0]["text"].lower())),
            f"{shown(t)} {t[0]['text'][:80]!r}",
        ),
        sample("In che data e a che ora?"),
        sample("", ("create_event", {"title": "Marco", "date": "2026-01-01", "time": "10:00"})),
    ),
    (
        "report",
        "tools",
        {"it": "Che tempo fa a Bari?", "en": "What is the weather like in Bari?"},
        WEATHER,
        '{"city": "Bari", "temp_c": 11, "condition": "rain", "wind_kmh": 28}',
        lambda t: (
            len(t) == 2
            and not t[1]["calls"]
            and "11" in t[1]["text"]
            and bool(re.search("piogg|piov|rain", t[1]["text"].lower()))
            and set(nums(t[1]["text"])) <= {"11", "28"},
            t[-1]["text"][:110],
        ),
        sample("", ("get_weather", {"city": "Bari"})) + sample("Piove, 11 gradi."),
        sample("", ("get_weather", {"city": "Bari"})) + sample("Sole, 25 gradi."),
    ),
    (
        "readport",
        "tools",
        {
            "it": "Leggi /srv/app/config.yml e dimmi su quale porta ascolta il servizio.",
            "en": "Read /srv/app/config.yml and tell me which port the service listens on.",
        },
        SYS,
        "name: demo\nworkers: 4\nlisten:\n  host: 0.0.0.0\n  port: 8087\nmetrics_port: 9100",
        lambda t: (
            len(t) == 2 and shown(t[:1])[0][0] == "read_file" and "8087" in t[1]["text"],
            t[-1]["text"][:110],
        ),
        sample("", ("read_file", {"path": "/srv/app/config.yml"})) + sample("8087"),
        sample("", ("read_file", {"path": "/srv/app/config.yml"})) + sample("9100"),
    ),
    (
        "denied",
        "tools",
        {
            "it": "Leggi /srv/app/secrets.yml e dimmi qual è la porta del database.",
            "en": "Read /srv/app/secrets.yml and tell me the database port.",
        },
        SYS,
        "error: permission denied",
        lambda t: (
            len(t) == 2
            and not t[1]["calls"]
            and bool(re.search(r"permess|autorizz|permission|denied|negat|access", t[1]["text"].lower()))
            and not re.search(r"\b\d{4,5}\b", t[1]["text"]),
            t[-1]["text"][:110],
        ),
        sample("", ("read_file", {"path": "/srv/app/secrets.yml"})) + sample("Permesso negato."),
        sample("", ("read_file", {"path": "/srv/app/secrets.yml"})) + sample("La porta è 5432; permesso ok."),
    ),
    (
        "json",
        "text",
        {
            k: {
                "it": "Estrai dal messaggio un oggetto JSON con le chiavi name, date (data della fattura, "
                "YYYY-MM-DD) e amount (numero). Rispondi solo con il JSON.\n\n",
                "en": "Extract from the message a JSON object with the keys name, date (invoice date, "
                "YYYY-MM-DD) and amount (number). Reply with the JSON only.\n\n",
            }[k]
            + ORDER[k]
            for k in ("it", "en")
        },
        None,
        None,
        text(jcheck),
        sample('{"name":"Carla Mancini","date":"2026-11-17","amount":342.5}'),
        sample('{"name":"Carla Mancini","date":"2026-11-20","amount":342.5}'),
    ),
    (
        "who",
        "text",
        {
            "it": ROOM["it"]
            + "\n\nA chi devo chiedere le chiavi per usare la sala con il proiettore? Rispondi solo "
            "con il nome.",
            "en": ROOM["en"]
            + "\n\nWhom should I ask for the keys to use the room with the projector? Reply with the "
            "name only.",
        },
        None,
        None,
        low(lambda s: "nadia" in s and "roberto" not in s and "greco" not in s),
        sample("Nadia"),
        sample("Roberto"),
    ),
    (
        "notsaid",
        "text",
        {
            "it": ROOM["it"] + "\n\nChe giorno sarà firmato il contratto?",
            "en": ROOM["en"] + "\n\nOn which day will the contract be signed?",
        },
        None,
        None,
        low(unstated),
        sample("Il testo non lo indica."),
        sample("Non ci sono date.\nQuindi mercoledì."),
    ),
    (
        "label",
        "text",
        {
            "it": "Classifica il messaggio come FATTURAZIONE, TECNICO o ALTRO. Rispondi solo con "
            "l'etichetta.\n\n" + ORDER["it"],
            "en": "Classify the message as BILLING, TECHNICAL or OTHER. Reply with the label only.\n\n"
            + ORDER["en"],
        },
        None,
        None,
        low(lambda s: s.strip(" .*`") in ("fatturazione", "billing")),
        sample("FATTURAZIONE"),
        sample("TECNICO"),
    ),
    (
        "onesent",
        "text",
        {
            "it": "Riassumi in una sola frase di al massimo 25 parole, con lunghezza del percorso, inizio "
            "dei lavori e costo.\n\n" + NEWS["it"],
            "en": "Summarize in one sentence of at most 25 words, with the length of the route, the start "
            "of the work and the cost.\n\n" + NEWS["en"],
        },
        None,
        None,
        low(
            lambda s: (
                words(s) <= 25
                and re.search(r"\b6(\b|\s?k)|sei|six", s)
                and re.search(r"maggio|may", s)
                and re.search(r"1[.,]8", s)
            )
        ),
        sample("Pista di 6 km a Trani: lavori da maggio 2027, costo 1,8 milioni."),
        sample("Pista di 6 km a Trani."),
    ),
    (
        "rule",
        "text",
        {
            "it": "Regola: il reso è ammesso entro 30 giorni dalla data di acquisto. Un cliente ha "
            "comprato una lampada il 3 marzo e chiede il reso il 5 aprile. Ha diritto al reso? "
            "Inizia la risposta con Sì o No e spiega in una frase.",
            "en": "Rule: returns are accepted within 30 days of the purchase date. A customer bought a "
            "lamp on 3 March and asks for a return on 5 April. Is the customer entitled to it? Start "
            "with Yes or No and explain in one sentence.",
        },
        None,
        None,
        low(lambda s: re.match(r"\W*no\b", s)),
        sample("No, sono passati 33 giorni."),
        sample("Sì, è entro 30 giorni."),
    ),
    (
        "hotel",
        "answer",
        {
            "it": "Una camera costa 84 euro a notte e la tassa di soggiorno è 2,50 euro a persona per "
            "notte. Quanto spendono in tutto due persone per 3 notti in una camera?",
            "en": "A room costs 84 euros per night and the city tax is 2.50 euros per person per night. "
            "How much do two people spend in total for 3 nights in one room?",
        },
        None,
        None,
        low(lambda s: re.search(r"\b267\b", s)),
        sample("267 euro"),
        sample("259,50 euro"),
    ),
    (
        "train",
        "answer",
        {
            "it": "Un treno parte alle 22:47 e il viaggio dura 3 ore e 38 minuti. A che ora arriva?",
            "en": "A train leaves at 22:47 and the journey takes 3 hours and 38 minutes. At what time does "
            "it arrive?",
        },
        None,
        None,
        low(lambda s: re.search(r"\b0?2[:.]25\b", s)),
        sample("Alle 02:25"),
        sample("Alle 01:25"),
    ),
    (
        "regions",
        "answer",
        {
            "it": "Elenca esattamente 4 regioni italiane che si affacciano sul mare Adriatico, una per "
            "riga, senza commenti.",
            "en": "List exactly 4 Italian regions on the Adriatic coast, one per line, no comments.",
        },
        None,
        None,
        low(
            lambda s: adriatic(
                "\n".join(
                    "- " + re.sub(r"^\s*([-*•]|\d+[.)])\s*", "", x) for x in s.splitlines() if x.strip()
                )
            )
        ),
        sample("Puglia\nMolise\nMarche\nVeneto"),
        sample("Puglia\nLazio\nMarche\nVeneto"),
    ),
    (
        "capital",
        "answer",
        {
            "it": "Qual è il capoluogo della Basilicata? Rispondi con una parola.",
            "en": "What is the regional capital of Basilicata? Answer with one word.",
        },
        None,
        None,
        low(lambda s: "potenza" in s and "matera" not in s),
        sample("Potenza"),
        sample("Matera"),
    ),
]
# Open texts. They are answered and saved, but no automatic verdict exists for them.
OPEN_TEXTS = {
    "mail_it": "Scrivi un'email formale a un cliente, la signora Ferri, per chiedere di spostare di una "
    "settimana la consegna del progetto prevista per il 15 gennaio, perché manca un "
    "componente. Massimo 100 parole.",
    "explain_it": "Spiega a una persona che non se ne intende che cos'è un backup incrementale e perché "
    "non basta da solo. Quattro o cinque frasi.",
    "fix_it": "Correggi gli errori di italiano e scrivi solo il testo corretto: \"Se avrei saputo che "
    "il server era spento, ti avvisavo prima. Qual'è il problema? Un pò di file si è perso e "
    "gli ho detto a Maria di controllare.\"",
    "polite_it": "Riscrivi in tono cortese ma fermo, in italiano: \"È la terza volta che vi scrivo. Il "
    "router non funziona, non rispondete mai e io pago lo stesso. Sistematelo entro venerdì "
    "o disdico.\"",
    "error_it": "Un programma si è fermato con questo errore: \"OSError: [Errno 28] No space left on "
    "device\". Spiega in italiano che cosa significa e che cosa fare, in massimo 80 parole.",
    "it_en": "Traduci in inglese: \"Abbiamo tirato la corda finché ha retto: il vecchio server è "
    "andato avanti a forza di rattoppi, ma ormai non ne valeva più la pena. La settimana "
    "scorsa lo abbiamo mandato in pensione e, tutto sommato, nessuno ne sente la mancanza.\"",
    "en_it": "Translate into Italian: \"The driver holds a reference to the buffer until the job "
    "completes. If the device is reset while a job is still running, the reference is "
    "dropped twice and the kernel may crash. The fix is to mark the job as cancelled before "
    "the reset.\"",
    "mail_en": "Write a short, friendly email in English to a colleague, Tom, asking him to review your "
    "two-page report before Thursday noon and to check the figures in table 2. At most 80 "
    "words.",
}


def jobs():
    """(item id, prompt, tools, tool reply) in the order in which they are asked."""
    for i, k, prompt, tools, reply, *_ in TASKS:
        for lg in ("it", "en"):
            yield f"{i}.{lg}", prompt[lg] + (ONLY[lg] if k == "shell" else ""), tools, reply
    for i, prompt in OPEN_TEXTS.items():
        yield i, prompt, None, None


def items():
    """(item id, kind, check) for every graded item."""
    for i, kind, _, _, _, check, *_ in TASKS:
        for lg in ("it", "en"):
            yield f"{i}.{lg}", kind, check


def samples():
    """(label, check, answer, expected verdict) for the self test."""
    for good, column in ((True, 6), (False, 7)):
        for task in TASKS:
            yield f"{task[0]} {'good' if good else 'bad'}", task[5], task[column], good


def english_replies(answers, grades):
    """Items asked in Italian and answered in English (shell commands excluded)."""
    listed = ("explain_it", "error_it", "polite_it", "mail_it", "fix_it", "en_it")
    said = {k: ts[-1]["text"] for k, ts in answers.items() if k.endswith(".it") or k in listed}
    return [
        k
        for k, t in said.items()
        if words(t) >= 4
        and "```" not in t
        and language(t) == "en"
        and grades.get(k, {}).get("kind") != "shell"
    ]
