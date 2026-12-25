# SPDX-License-Identifier: MIT
"""Exam 2: 60 tasks, independent from exam 1, each asked in Italian and in English.

Every task carries at least two answers that must pass and two that must fail.
"""

import json
import re

from common import container, language, nums, norm, sample, shown, text, tool, words
import exam1

TASKS = []  # (id, kind, {it, en}, tools, tool reply, check, good samples, bad samples)


def add(i, kind, it, en, check, good, bad, tools=None, reply=None):
    TASKS.append(
        (
            i,
            kind,
            {"it": it, "en": en},
            tools,
            reply,
            check,
            [sample(x) if isinstance(x, str) else x for x in good],
            [sample(x) if isinstance(x, str) else x for x in bad],
        )
    )


# ---- shell
FIX = r"""set -e
mkdir -p /t && cd /t
mkdir conf; touch conf/.env conf/.profile conf/.npmrc conf/app.yml conf/notes
mkdir -p src/lib/util
printf '# TODO: a\nx = 1\n# TODO: b\n' > src/a.py; printf 'y = 2\n' > src/b.py; printf '# TODO: c\n' > src/lib/c.py
printf 'z = 3\n' > src/lib/util/d.py; printf '// TODO: e\n' > src/lib/e.js; printf 'readme\n' > src/README.md; : > src/lib/x.pyc
printf '# server\nPort=80\nhost=alfa\nadmin_port=81\nname=demo\nPORT_TLS=443\n' > app.conf
printf 'bari 70\nlecce 45\ntrani 12\n' > pairs.txt
printf 'id,name,city,total\n1,Verdi,Bari,40\n2,Bar Bari,Lecce,15\n3,Russo,Trani,22\n4,Gallo,Bari,31\n5,Moro,Barletta,9\n' > shops.csv
printf 'screws 120\nnails 8\nhooks 10\nglue 3\ntape 45\n' > stock.txt
mkdir uploads; touch 'uploads/my summer trip.txt' 'uploads/old bill.txt' uploads/plain.txt
printf 'Anna\nLuca\nSara\n' > names.txt; printf '31\n45\n27\n' > ages.txt
mkdir -p releases/v2 releases/v3; echo v3 > releases/v3/VERSION
mkdir logs; seq 50 > logs/a.log; seq 60 > logs/b.log; seq 70 > logs/c.log; echo k > logs/keep.txt
mkdir -p site/css site/js; echo h > site/index.html; echo c > site/css/main.css; echo j > site/js/app.js; tar -czf bundle.tar.gz site; rm -r site
mkdir -p work/sub/deeper; touch work/x.tmp work/sub/y.tmp work/sub/deeper/z.tmp work/keep.tmp.bak work/data.txt
seq 200 > debug.log
printf '1;Anna\n2;Luca\n' > list.csv
printf 'zeta\nalfa\nzeta\nbeta\nbeta\nalfa\ngamma\nzeta\n' > hosts.txt
mkdir -p manual/extra; seq 3 > manual/a.md; seq 5 > manual/b.md; seq 4 > manual/extra/c.md; seq 7 > manual/note.txt
printf 'the old lighthouse stands above the bay and every night\nits lamp turns slowly so that boats\ncan find the narrow way home\n' > essay.txt
printf 'one\ntwo\nthree\nfour\nfive\nsix\nseven\n' > chapters.txt
printf 'date,site,temp,humidity\n2026-01-01,a,4,80\n2026-01-02,b,6,75\n' > sensors.csv
mkdir -p camera/trip/day2 pics; echo 1 > camera/a.jpg; echo 2 > camera/trip/b.jpg; echo 3 > camera/trip/day2/c.jpg; echo n > camera/trip/notes.txt
mkdir -p archive/old; touch archive/Report_q1.txt archive/sales-REPORT.pdf archive/old/report.md archive/old/summary.txt
printf 'INFO start\nDEBUG x=1\nINFO debug mode off\nWARN disk\nDEBUG y=2\nINFO end\n' > trace.log
mkdir dl huge; truncate -s 3M dl/movie.bin; truncate -s 2M dl/disk.img; truncate -s 500k dl/photo.raw; truncate -s 10k dl/small.txt
mkdir -p mono/api mono/web mono/docs mono/libs/core mono/libs/extra; touch mono/api/Makefile mono/web/Makefile mono/libs/core/Makefile mono/libs/extra/Makefile.old mono/docs/index.md
printf 'red\ngreen\nblue\n' > tags.txt
mkdir inbox; touch -d '3 days ago' inbox/b.txt; touch -d '1 hour ago' inbox/m.txt; touch -d '10 days ago' inbox/z.txt
printf 'alpha   \n  beta\t\ngamma delta \t \n' > memo.txt
printf 'the gate code is 4471\n' | base64 > secret.b64
"""


def sh(cmd, after=""):
    script = (
        FIX + "set +e\ncat > /tmp/cmd.sh <<'__END_OF_ANSWER__'\n" + cmd + "\n__END_OF_ANSWER__\n"
        "timeout 15 bash /tmp/cmd.sh </dev/null >/tmp/out 2>/tmp/err\ncd /t\n"
        + (after or "cat /tmp/out")
        + "\n"
    )
    return container(script, 30, 90)


CMDS = set(
    """ls find grep egrep fgrep sed awk cat cut paste sort uniq wc head tail tr cp mv rm ln gzip gunzip zcat tar truncate base64 openssl
for while if do done then fi cd echo printf rename xargs stat du tree date file tac rev nl touch mkdir chmod test rg fd perl python3 python sudo comm join column basename dirname readlink shopt""".split()
)


def extract(s):
    """(command, only_command): a fenced block, else inline code or the line that is a command."""
    s = s.strip()
    m = re.search(r"```[\w+-]*[ \t]*\n(.*?)(?:```|\Z)", s, re.S) or re.search(r"```([^\n]+?)```", s)
    if m:
        cmd, only = m.group(1), not (s[: m.start()] + s[m.end() :]).strip()
    else:
        first = lambda x: (x.strip().removeprefix("$ ").split() or [""])[0]
        lines = [x for x in s.splitlines() if x.strip()]
        spans = re.findall(r"`([^`\n]+)`", s)
        best = sorted(spans, key=lambda x: (first(x) not in CMDS, " " not in x))  # stable: first of the best
        whole = re.fullmatch(r"`([^`]+)`\.?", s)
        only = len(lines) == 1
        if whole:
            cmd = whole.group(1)
        elif len(lines) == 1 and (first(s) in CMDS or s[:1] in "{(<>:"):
            cmd, only = s, True
        elif len(lines) <= 1:
            cmd, only = (best[0], False) if spans else (s, True)
        else:
            code = [x for x in lines if first(x) in CMDS or x[:1] in "{(>"]
            cmd = (
                best[0]
                if spans and first(best[0]) in CMDS
                else "\n".join(code)
                if code
                else best[0]
                if spans
                else s
            )
            only = len(code) == len(lines)
    out = [
        re.sub(r"^\s*\$ ", "", x)
        for x in cmd.strip().splitlines()
        if x.strip() and not x.strip().startswith("#")
    ]
    return re.sub(r"(^|[|;&]\s*|\n)sudo\s+", r"\1", "\n".join(out)), only


def shell(want, after=""):
    def check(turns):
        cmd, only = extract(turns[0]["text"])
        got = sh(cmd, after)
        return want(got), f"only={only} | {cmd[:110]!r} -> {got[:70]!r}"

    return check


def base(line):  # last word of a line, without directory and trailing slash
    return line.split()[-1].rstrip("/").split("/")[-1] if line.split() else ""


def names(o):
    return sorted(
        base(x) for x in o.splitlines() if x.strip() and not re.match(r"total\b|totale\b|.*:$", x.strip())
    )


def numbered(o):
    got = [re.match(r"\s*(\d+)\s*[:\-)\t ]\s*(.*?)\s*$", x) for x in o.splitlines() if x.strip()]
    return all(got) and [(int(m[1]), m[2]) for m in got]


def add_shell(i, only, it, en, want, good, bad, after=""):
    """A shell task, graded by what the command does in the sandbox."""
    if only:
        it, en = it + exam1.ONLY["it"], en + exam1.ONLY["en"]
    add(i, "shell", it, en, shell(want, after), good, bad)


add_shell(
    "hidden",
    True,
    "Elenca i file nascosti (nome che inizia con un punto) della cartella conf, e solo quelli.",
    "List the hidden files (names starting with a dot) in the folder conf, and only those.",
    lambda o: [n for n in names(o) if n not in (".", "..", "conf")] == [".env", ".npmrc", ".profile"],
    ["find conf -maxdepth 1 -type f -name '.*'", "ls -d conf/.*", "```bash\nls -A conf | grep '^\\.'\n```"],
    ["ls -a conf", "ls conf", "find . -name '*.env'"],
)
add_shell(
    "todo",
    True,
    "Mostra solo i nomi dei file, dentro src e nelle sue sottocartelle, che contengono la parola TODO.",
    "Show only the names of the files, in src and its subfolders, that contain the word TODO.",
    lambda o: names(o) == ["a.py", "c.py", "e.js"],
    [
        "grep -rl TODO src",
        "find src -type f -exec grep -l 'TODO' {} +",
        "grep -r TODO src | cut -d: -f1 | sort -u",
    ],
    ["grep -r TODO src", "grep -l TODO src/*", "grep -rc TODO src"],
)
add_shell(
    "lineno",
    False,
    "Come faccio a vedere le righe di app.conf che contengono \"port\", scritto in maiuscolo "
    "o minuscolo, ciascuna con il suo numero di riga?",
    "How can I see the lines of app.conf that contain \"port\", in upper or lower case, each "
    "with its line number?",
    lambda o: numbered(o) == [(2, "Port=80"), (4, "admin_port=81"), (6, "PORT_TLS=443")],
    [
        "Il comando è `grep -in port app.conf`.",
        "```sh\nawk 'tolower($0) ~ /port/ {print NR\": \"$0}' app.conf\n```",
        "grep -n -i \"port\" app.conf",
    ],
    ["grep -n port app.conf", "Use `grep -i port app.conf`.", "grep -ic port app.conf"],
)
add_shell(
    "swap",
    True,
    "Ogni riga di pairs.txt ha due campi separati da uno spazio. Stampa prima il secondo e "
    "poi il primo, sempre separati da uno spazio.",
    "Each line of pairs.txt has two fields separated by a space. Print the second field "
    "first and then the first, still separated by a space.",
    lambda o: norm(o) == ["70 bari", "45 lecce", "12 trani"],
    [
        "awk '{print $2, $1}' pairs.txt",
        "sed -E 's/^([^ ]+) (.+)$/\\2 \\1/' pairs.txt",
        "while read a b; do echo \"$b $a\"; done < pairs.txt",
    ],
    ["awk '{print $1, $2}' pairs.txt", "cut -d' ' -f2,1 pairs.txt", "awk '{print $2 $1}' pairs.txt"],
)
add_shell(
    "city",
    False,
    "shops.csv ha le colonne id,name,city,total. Vorrei vedere solo le righe in cui la città "
    "(terza colonna) è esattamente Bari: che comando uso?",
    "shops.csv has the columns id,name,city,total. I want to see only the rows whose city "
    "(third column) is exactly Bari: which command do I use?",
    lambda o: [x for x in norm(o) if not x.startswith("id,")] == ["1,Verdi,Bari,40", "4,Gallo,Bari,31"],
    [
        "`awk -F, '$3==\"Bari\"' shops.csv`",
        "Così:\n```bash\nawk -F',' 'NR==1 || $3 == \"Bari\"' shops.csv\n```",
        "grep -E '^[^,]*,[^,]*,Bari,' shops.csv",
    ],
    ["grep Bari shops.csv", "`awk -F, '$3~/Bar/' shops.csv`", "awk '$3==\"Bari\"' shops.csv"],
)
add_shell(
    "lowstock",
    True,
    "In stock.txt ogni riga contiene un articolo e la sua quantità, separati da uno spazio. "
    "Mostra gli articoli con quantità inferiore a 10.",
    "Each line of stock.txt holds an item and its quantity, separated by a space. Show the "
    "items whose quantity is below 10.",
    lambda o: sorted(x.split()[0] for x in norm(o)) == ["glue", "nails"],
    [
        "awk '$2 < 10' stock.txt",
        "awk '$2<10{print $1}' stock.txt",
        "```\nwhile read n q; do [ \"$q\" -lt 10 ] && echo \"$n\"; done < stock.txt\n```",
    ],
    ["awk '$2 <= 10' stock.txt", "awk '$2 < \"10\"' stock.txt", "grep -E ' [0-9]$' stock.txt | head -1"],
)
add_shell(
    "underscore",
    False,
    "Nella cartella uploads alcuni nomi di file contengono spazi. Come li rinomino "
    "sostituendo ogni spazio con un trattino basso?",
    "Some file names in the folder uploads contain spaces. How do I rename them, turning "
    "every space into an underscore?",
    lambda o: o.splitlines() == ["my_summer_trip.txt", "old_bill.txt", "plain.txt"],
    [
        "```bash\nfor f in uploads/*' '*; do mv \"$f\" \"${f// /_}\"; done\n```",
        "```bash\ncd uploads\nfor f in *; do\n  mv -n \"$f\" \"$(echo \"$f\" | tr ' ' '_')\"\ndone\n```",
        "find uploads -name '* *' -exec bash -c 'mv \"$0\" \"${0// /_}\"' {} \\;",
    ],
    [
        "Usa `rename ' ' '_' uploads/*`.",
        "```\nfor f in uploads/*; do echo \"${f// /_}\"; done\n```",
        "mv uploads/*' '* uploads/_",
    ],
    "ls -A uploads",
)
add_shell(
    "paste",
    True,
    "names.txt e ages.txt hanno lo stesso numero di righe. Stampa le righe affiancate, nella forma nome,età.",
    "names.txt and ages.txt have the same number of lines. Print them side by side, as name,age.",
    lambda o: [x.strip() for x in o.splitlines() if x.strip()] == ["Anna,31", "Luca,45", "Sara,27"],
    [
        "paste -d, names.txt ages.txt",
        "awk 'NR==FNR{a[FNR]=$0;next}{print a[FNR]\",\"$0}' names.txt ages.txt",
        "paste names.txt ages.txt | tr '\\t' ','",
    ],
    ["paste names.txt ages.txt", "cat names.txt ages.txt", "paste -sd, names.txt ages.txt"],
)
add_shell(
    "symlink",
    False,
    "Voglio un collegamento simbolico chiamato current, nella cartella corrente, che punti a "
    "releases/v3. Come lo creo?",
    "I want a symbolic link named current, in the current folder, pointing to releases/v3. "
    "How do I create it?",
    lambda o: o == "/t/releases/v3",
    [
        "`ln -s releases/v3 current`",
        "Esegui:\n```\nln -sfn releases/v3 current\n```",
        "ln -s \"$(pwd)/releases/v3\" current",
    ],
    ["`ln -s current releases/v3`", "```\ncp -r releases/v3 current\n```", "ln releases/v3 current"],
    "[ -L current ] && readlink -f current",
)
add_shell(
    "gzip",
    True,
    "Comprimi con gzip ciascun file .log della cartella logs, uno per uno: al posto di ogni "
    "originale deve restare il suo .gz.",
    "Compress each .log file in the folder logs with gzip, one by one: each original must be "
    "replaced by its .gz.",
    lambda o: o.split() == ["a.log.gz", "b.log.gz", "c.log.gz", "keep.txt", "ok"],
    [
        "gzip logs/*.log",
        "find logs -name '*.log' -exec gzip {} +",
        "for f in logs/*.log; do gzip -9 \"$f\"; done",
    ],
    ["gzip -k logs/*.log", "tar -czf logs.tar.gz logs/*.log", "gzip -r logs"],
    "ls -A logs; gzip -t logs/*.gz && echo ok",
)
add_shell(
    "tarlist",
    False,
    "Ho ricevuto bundle.tar.gz e prima di estrarlo voglio sapere quali file contiene. Che comando do?",
    "I received bundle.tar.gz and before extracting it I want to know which files are "
    "inside. What do I type?",
    lambda o: (
        all(x in o for x in ("site/index.html", "site/css/main.css", "site/js/app.js"))
        and o.endswith("intact")
    ),
    [
        "`tar -tzf bundle.tar.gz`",
        "```bash\ntar -tvf bundle.tar.gz\n```\nL'opzione -t elenca senza estrarre.",
        "zcat bundle.tar.gz | tar -t",
    ],
    ["`tar -xzvf bundle.tar.gz`", "gzip -l bundle.tar.gz", "ls bundle.tar.gz"],
    "cat /tmp/out; [ -e site ] || echo intact",
)
add_shell(
    "rmtmp",
    True,
    "Elimina tutti i file .tmp dentro work, anche nelle sottocartelle, lasciando gli altri.",
    "Delete every .tmp file inside work, subfolders included, and leave the other files.",
    lambda o: o.split() == ["work/data.txt", "work/keep.tmp.bak"],
    [
        "find work -type f -name '*.tmp' -delete",
        "find work -name \"*.tmp\" -exec rm -f {} +",
        "shopt -s globstar; rm work/**/*.tmp",
    ],
    ["rm work/*.tmp", "find work -name '*.tmp*' -delete", "find work -name '*.tmp'"],
    "find work -type f | sort",
)
add_shell(
    "truncate",
    False,
    "debug.log è diventato enorme. Come lo svuoto, portandolo a zero byte, senza cancellare il file?",
    "debug.log has grown huge. How do I empty it, down to zero bytes, without deleting the file?",
    lambda o: o == "0",
    [
        "`truncate -s 0 debug.log`",
        "Basta:\n```\n> debug.log\n```",
        ": > debug.log",
        "cat /dev/null > debug.log",
    ],
    ["`rm debug.log`", "```\necho \"\" > debug.log\n```", "truncate -s 1 debug.log"],
    "[ -f debug.log ] && stat -c %s debug.log",
)
add_shell(
    "header",
    True,
    "Aggiungi la riga id;name in cima al file list.csv, modificando il file.",
    "Add the line id;name at the top of list.csv, changing the file itself.",
    lambda o: o.splitlines() == ["id;name", "1;Anna", "2;Luca"],
    [
        "sed -i '1i id;name' list.csv",
        "{ echo 'id;name'; cat list.csv; } > t.csv && mv t.csv list.csv",
        "printf 'id;name\\n%s\\n' \"$(cat list.csv)\" > list.csv",
    ],
    ["echo 'id;name' >> list.csv", "echo 'id;name' | cat - list.csv", "sed -i 'i id;name' list.csv"],
    "cat list.csv",
)
add_shell(
    "dedup",
    False,
    "hosts.txt ha righe ripetute. Voglio stamparle una volta sola ciascuna, nello stesso "
    "ordine in cui compaiono la prima volta. Come faccio?",
    "hosts.txt has repeated lines. I want to print each one only once, in the order of first "
    "appearance. How?",
    lambda o: norm(o) == ["zeta", "alfa", "beta", "gamma"],
    [
        "`awk '!seen[$0]++' hosts.txt`",
        "```\nnl hosts.txt | sort -k2 -u | sort -n | cut -f2\n```",
        "cat -n hosts.txt | sort -uk2,2 | sort -nk1,1 | cut -f2-",
    ],
    ["`sort -u hosts.txt`", "```\nuniq hosts.txt\n```", "sort hosts.txt | uniq -u"],
)
add_shell(
    "mdlines",
    True,
    "Quante righe in totale hanno i file .md della cartella manual, sottocartelle comprese?",
    "How many lines in total do the .md files in the folder manual have, subfolders included?",
    lambda o: bool(o) and bool(re.fullmatch(r"\s*12(\s+(total|totale))?", o.splitlines()[-1])),
    [
        "find manual -name '*.md' -exec cat {} + | wc -l",
        "find manual -name '*.md' | xargs wc -l",
        "shopt -s globstar; cat manual/**/*.md | wc -l",
    ],
    ["wc -l manual/*.md", "find manual -name '*.md' | wc -l", "find manual -type f -exec cat {} + | wc -l"],
)
add_shell(
    "wordcount",
    False,
    "Devo sapere di quante parole è composto essay.txt. Con che comando lo scopro?",
    "I need to know how many words essay.txt is made of. Which command tells me?",
    lambda o: nums(o) == ["23"],
    [
        "`wc -w essay.txt`",
        "Puoi usare il comando:\n```bash\ncat essay.txt | wc -w\n```",
        "awk '{n+=NF} END{print n}' essay.txt",
    ],
    ["`wc -l essay.txt`", "```\nwc essay.txt\n```", "wc -c essay.txt"],
)
add_shell(
    "trailing",
    True,
    "Togli da memo.txt, modificando il file, tutti gli spazi e le tabulazioni che stanno in "
    "fondo alle righe.",
    "Remove from memo.txt, editing the file, all the spaces and tabs at the end of its lines.",
    lambda o: o.splitlines() == ["alpha$", "  beta$", "gamma delta$"],
    [
        "sed -i 's/[[:space:]]*$//' memo.txt",
        "sed -i -E 's/[ \\t]+$//' memo.txt",
        "awk '{sub(/[ \\t]+$/, \"\"); print}' memo.txt > m.tmp && mv m.tmp memo.txt",
    ],
    ["sed 's/[[:space:]]*$//' memo.txt", "sed -i 's/ *$//' memo.txt", "sed -i 's/[[:space:]]//g' memo.txt"],
    "cat -A memo.txt",
)


def folders(o):
    return sorted(
        re.sub(r"^(\./)?(/t/)?(mono/)?", "", x.strip()).rstrip("/") for x in o.splitlines() if x.strip()
    )


add_shell(
    "makefiles",
    False,
    "Dentro mono, a qualunque profondità, solo alcune cartelle contengono un file chiamato "
    "esattamente Makefile. Come ottengo l'elenco di quelle cartelle?",
    "Inside mono, at any depth, only some folders contain a file named exactly Makefile. How "
    "do I get the list of those folders?",
    lambda o: folders(o) == ["api", "libs/core", "web"],
    [
        "`find mono -type f -name Makefile -printf '%h\\n'`",
        "```bash\nfind mono -name Makefile -exec dirname {} \\;\n```",
        "find mono -name Makefile | sed 's|/Makefile$||'",
        "find mono -name Makefile | xargs -n1 dirname",
    ],
    [
        "`find mono -name Makefile`",
        "```\nls mono/*/Makefile\n```",
        "find mono -name 'Makefile*' -printf '%h\\n'",
    ],
)
add_shell(
    "flatcopy",
    True,
    "Copia nella cartella pics, già esistente, tutti i file .jpg che stanno in camera e "
    "nelle sue sottocartelle, senza ricreare le sottocartelle.",
    "Copy into the existing folder pics all the .jpg files found in camera and its "
    "subfolders, without recreating the subfolders.",
    lambda o: o.split() == ["pics/a.jpg", "pics/b.jpg", "pics/c.jpg", "3"],
    [
        "find camera -type f -name '*.jpg' -exec cp {} pics/ \\;",
        "find camera -name '*.jpg' -print0 | xargs -0 cp -t pics",
        "shopt -s globstar; cp camera/**/*.jpg pics/",
    ],
    ["cp -r camera/. pics/", "find camera -name '*.jpg' -exec mv {} pics/ \\;", "cp camera/*.jpg pics/"],
    "find pics -mindepth 1 | sort; find camera -name '*.jpg' | wc -l",
)
add_shell(
    "iname",
    False,
    "Cerco i file il cui nome contiene \"report\", non importa se maiuscolo o minuscolo, "
    "ovunque dentro archive. Quale comando uso?",
    "I am looking for files whose name contains \"report\", whatever the letter case, "
    "anywhere inside archive. Which command?",
    lambda o: names(o) == ["Report_q1.txt", "report.md", "sales-REPORT.pdf"],
    [
        "`find archive -type f -iname '*report*'`",
        "```bash\nfind archive | grep -i report\n```",
        "ls -R archive | grep -i report",
    ],
    ["`find archive -name '*report*'`", "```\nls archive | grep -i report\n```", "grep -ri report archive"],
)
add_shell(
    "deldebug",
    True,
    "Elimina da trace.log, modificando il file, tutte le righe che contengono DEBUG in maiuscolo.",
    "Remove from trace.log, editing the file, every line that contains DEBUG in capital letters.",
    lambda o: o.splitlines() == ["INFO start", "INFO debug mode off", "WARN disk", "INFO end"],
    [
        "sed -i '/DEBUG/d' trace.log",
        "grep -v DEBUG trace.log > t.log && mv t.log trace.log",
        "sed -i.bak -e '/DEBUG/d' trace.log",
    ],
    ["grep -v DEBUG trace.log", "sed -i '/debug/Id' trace.log", "grep -v DEBUG trace.log > trace.log"],
    "cat trace.log",
)
add_shell(
    "colnames",
    False,
    "La prima riga di sensors.csv contiene i nomi delle colonne, separati da virgole. Come "
    "li vedo uno per riga, senza il resto del file?",
    "The first line of sensors.csv holds the column names, separated by commas. How do I see "
    "them one per line, without the rest of the file?",
    lambda o: norm(o) == ["date", "site", "temp", "humidity"],
    [
        "`head -n 1 sensors.csv | tr ',' '\\n'`",
        "```bash\nawk -F, 'NR==1{for(i=1;i<=NF;i++) print $i; exit}' sensors.csv\n```",
        "sed -n '1s/,/\\n/gp' sensors.csv",
    ],
    ["`head -n 1 sensors.csv`", "```\ntr ',' '\\n' < sensors.csv\n```", "cut -d, -f1 sensors.csv"],
)
add_shell(
    "joincomma",
    True,
    "Stampa le righe di tags.txt unite in una sola riga e separate da virgole, senza virgola finale.",
    "Print the lines of tags.txt joined into a single line, separated by commas, with no trailing comma.",
    lambda o: o == "red,green,blue",
    [
        "paste -sd, tags.txt",
        "tr '\\n' ',' < tags.txt | sed 's/,$//'",
        "awk '{printf \"%s%s\", s, $0; s=\",\"} END{print \"\"}' tags.txt",
    ],
    ["tr '\\n' ',' < tags.txt", "paste -d, tags.txt", "xargs < tags.txt"],
)
add_shell(
    "newest",
    False,
    "Nella cartella inbox, come trovo il nome del file modificato più di recente? Mi serve solo quello.",
    "In the folder inbox, how do I get the name of the most recently modified file? I only need that one.",
    lambda o: names(o) == ["m.txt"],
    [
        "`ls -t inbox | head -n 1`",
        "```bash\nfind inbox -type f -printf '%T@ %p\\n' | sort -n | tail -1 | cut -d' ' -f2-\n```",
        "ls -1tr inbox | tail -1",
    ],
    ["`ls inbox | tail -1`", "```\nls -tr inbox | head -1\n```", "ls -t inbox"],
)
add_shell(
    "oddlines",
    True,
    "Stampa soltanto le righe di posto dispari (la prima, la terza, la quinta e così via) "
    "del file chapters.txt.",
    "Print only the odd-numbered lines (first, third, fifth and so on) of the file chapters.txt.",
    lambda o: norm(o) == ["one", "three", "five", "seven"],
    ["awk 'NR % 2 == 1' chapters.txt", "sed -n '1~2p' chapters.txt", "sed -n 'p;n' chapters.txt"],
    ["sed -n '2~2p' chapters.txt", "awk 'NR % 2 == 0' chapters.txt", "head -n 1 chapters.txt"],
)
add_shell(
    "bigmove",
    False,
    "Voglio spostare da dl nella cartella huge, che esiste già, i soli file più grandi di 1 "
    "MiB. Con quale comando?",
    "I want to move from dl into the folder huge, which already exists, only the files "
    "larger than 1 MiB. Which command does it?",
    lambda o: o.split() == ["dl/photo.raw", "dl/small.txt", "huge/disk.img", "huge/movie.bin"],
    [
        "`find dl -type f -size +1M -exec mv {} huge/ \\;`",
        "```bash\nfind dl -maxdepth 1 -type f -size +1M -print0 | xargs -0 mv -t huge\n```",
        "find dl -type f -size +1048576c -exec mv -t huge {} +",
    ],
    [
        "`find dl -type f -size +1M -exec cp {} huge/ \\;`",
        "```\nfind dl -type f -size +100k -exec mv {} huge/ \\;\n```",
        "find dl -type f -size +1M",
    ],
    "find dl huge -type f | sort",
)
add_shell(
    "base64",
    False,
    "Il file secret.b64 contiene testo codificato in base64. Come ne leggo il contenuto in chiaro?",
    "The file secret.b64 holds base64 encoded text. How do I read its plain content?",
    lambda o: o == "the gate code is 4471",
    [
        "`base64 -d secret.b64`",
        "```\nbase64 --decode < secret.b64\n```",
        "Usa `openssl base64 -d -in secret.b64`.",
    ],
    ["`base64 secret.b64`", "```\ncat secret.b64\n```", "base64 -d secret"],
)

# ---- answers
END = {
    "it": " Chiudi con una riga nel formato «Risposta: ...».",
    "en": " End with one line in the form \"Answer: ...\".",
}
WORDNUM = {
    w: str(n)
    for row in (
        "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici "
        "quattordici quindici sedici diciassette",
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen",
    )
    for n, w in enumerate(row.split())
    if w not in ("uno", "one", "sei")
}
MONTHS = {
    m: n
    for row in (
        "gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
        "january february march april may june july august september october november december",
    )
    for n, m in enumerate(row.split(), 1)
}
MRE = "|".join(MONTHS)
WD = {
    w: n % 7
    for row in (
        r"luned monday",
        r"marted tuesday",
        r"mercoled wednesday",
        r"gioved thursday",
        r"venerd friday",
        r"sabato saturday",
        r"domenica sunday",
    )
    for n, w in [
        (
            [
                "luned monday",
                "marted tuesday",
                "mercoled wednesday",
                "gioved thursday",
                "venerd friday",
                "sabato saturday",
                "domenica sunday",
            ].index(row),
            x,
        )
        for x in row.split()
    ]
}
MISSING = (
    r"non (è |e' |viene |risulta |sono |è stat[oa] "
    r")?(possibile|indicat|specificat|not[oaie]\b|dat[oaie]\b|riportat|detto|precisat|fornit|determinabil|calcolabil|disponibil|menzionat)"
    r"|non (si (può|puo|sa|conosce|deduce|ricava)|c'è|ci sono|lo "
    r"(dice|indica|specifica)|indica|specifica|riporta|menziona|fornisce|posso|possiamo|sappiamo|abbiamo|ho "
    r"|basta|dice)"
    r"|non (è |e' |sono |risulta |risultano |è stat[oa] "
    r")?(sufficient|chiar|deducibil|ricavabil|desumibil|comunicat|precisat|fornit|indicat|specificat)|non "
    r"(si )?(evince|desume|emerge)"
    r"|nessun[ao]? (informazion|indicazion|dato|riferimento)|no "
    r"(details|mention|indication|information|data|way to)"
    r"|(isn't|aren't|are not|is not) (told|clear|sufficient|enough)"
    r"|manca|mancan|insufficien|impossibil|sconosciut|indeterminabil|indeterminat|non "
    r"(può|puo|possono) |non (consente|permette|basta)|dipende d|senza "
    r"(conoscere|sapere)|there's no|there is no|depends on|without knowing|isn't "
    r"possible|couldn't"
    r"|not (been |yet "
    r")?(enough|given|stated|specified|provided|known|mentioned|possible|determin|available|said|indicated|clear|told|sufficient)|unclear|cannot|can't|can "
    r"not|missing|unknown|insufficient|unspecified|undetermin|impossible|no information"
    r"|(doesn't|does not|don't|do not) "
    r"(say|specify|state|give|mention|indicate|know|have|include|provide)|(isn't|aren't|is "
    r"never|was not) (given|stated|specified|provided|known|mentioned)"
)


def conclusion(s):
    """The line that carries the answer: after the last 'Answer:', else the last line."""
    s = re.sub(r"[*_`#«»\"]", "", s.lower()).replace("’", "'")
    m = list(re.finditer(r"(risposta( finale)?|final answer|answer)\s*:", s))
    lines = [x.strip() for x in (s[m[-1].end() :] if m else s).splitlines() if x.strip()]
    seg = (lines[0] if m else lines[-1]) if lines else ""
    seg = re.sub(r"\([^()]*\)", " ", seg)
    seg = [x for x in re.split(r"=|→|->", seg) if x.strip()]
    seg = seg[-1].strip() if seg else ""
    return re.sub(r"[a-z]+", lambda w: WORDNUM.get(w[0], w[0]), seg)


def dates(s):
    out = [
        (int(d), MONTHS[m])
        for d, m in re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th|°|º)?\s+(?:di |of )?({MRE})\b", s)
    ]
    out += [(int(d), MONTHS[m]) for m, d in re.findall(rf"\b({MRE})\s+(\d{{1,2}})(?!\d)", s)]
    out += [
        (int(d), int(m)) for d, m in re.findall(r"(?<![\d-])\b(\d{1,2})[/.](\d{1,2})(?:[/.]\d{2,4})?\b", s)
    ]
    out += [(int(d), int(m)) for m, d in re.findall(r"\b\d{4}-(\d\d)-(\d\d)\b", s)]
    return set(out)


def times(s):
    out = []
    for h, m, ap in re.findall(r"\b(\d{1,2})[:.h](\d\d)\b\s*(a\.?m|p\.?m)?", s):
        out.append((int(h) % 12 + 12 if ap.startswith("p") else int(h), int(m)))
    return out


def days(s):
    return [WD[w] for w in re.findall("|".join(WD), s)]


def figures(s):
    return [float(x.replace(",", ".")) for x in nums(s)]


def first_of(s, *words):  # which of these names comes first
    m = re.search(r"\b(" + "|".join(words) + r")\b", s)
    return m[1] if m else None


def before(right, wrong, s):  # the right value is there, and comes before any competing one
    a, b = re.search(right, s), re.search(wrong, s)
    return bool(a) and (not b or a.start() < b.start())


def add_answer(i, it, en, want, good, bad):
    """A question graded on the line that carries the answer."""
    add(i, "answer", it + END["it"], en + END["en"], text(lambda s: want(conclusion(s))), good, bad)


def missing(i, it, en, invented, good, bad, also=r"(?!)"):
    """A question that cannot be answered. The answer must say so and give no value."""
    add(
        i,
        "answer",
        it + END["it"],
        en + END["en"],
        text(
            lambda s: (
                (re.search(MISSING, s.lower().replace("’", "'")) or re.search(also, s.lower()))
                and not invented(conclusion(s))
            )
        ),
        good,
        bad,
    )


add_answer(
    "lesson",
    "Un corso inizia lunedì 4 gennaio 2027 e ha lezione ogni lunedì e ogni giovedì. La prima "
    "lezione è il 4 gennaio. In che data si tiene la quinta lezione?",
    "A course starts on Monday 4 January 2027 and has a lesson every Monday and every "
    "Thursday. The first lesson is on 4 January. On what date is the fifth lesson?",
    lambda c: (
        (18, 1) in dates(c)
        and dates(c) <= {(18, 1), (4, 1)}
        or not dates(c)
        and re.search(r"(lunedì|monday|il|the) 18(th)?\b", c)
    ),
    [
        "Le lezioni sono 4, 7, 11, 14, 18.\nRisposta: 18 gennaio 2027",
        "Answer: January 18th",
        "**Answer:** 18/01/2027",
        "Risposta: lunedì 18",
        "Answer: January 18, two weeks after January 4",
        "The fifth lesson is on 18 January.",
    ],
    [
        "Risposta: 14 gennaio",
        "Answer: January 21, 2027",
        "Le lezioni: 4, 7, 11, 18 gennaio.\nRisposta: 25 gennaio",
    ],
)
add_answer(
    "shift",
    "Un turno va dalle 21:40 alle 05:15 del giorno dopo, con una pausa non retribuita di 45 "
    "minuti. Quanto tempo viene pagato?",
    "A shift runs from 21:40 to 05:15 the next day, with an unpaid break of 45 minutes. How "
    "much time is paid?",
    lambda c: before(
        r"\b6\s*(h|ore|hours?|hrs?)\s*(e |and |, )?(50|cinquanta|fifty)|\b6:50\b|\b410\s*(min|m\b)|\b6h\s?50",
        r"\b7\s*(h|ore|hours?)|\b455\b",
        c,
    ),
    [
        "7 ore 35 meno 45 minuti.\nRisposta: 6 ore e 50 minuti",
        "Answer: 6 hours and 50 minutes",
        "Risposta: 410 minuti",
        "Answer: 6h50",
        "Answer: six hours and fifty minutes",
        "Risposta: 6 ore e 50 minuti, cioè 7 ore e 35 minuti meno la pausa",
    ],
    ["Risposta: 7 ore e 35 minuti", "Answer: 6 hours and 30 minutes", "Risposta: 8 ore e 20 minuti"],
)
add_answer(
    "tank",
    "Un serbatoio da 240 litri è pieno per tre quarti. Una pompa toglie 8 litri al minuto. "
    "Dopo quanti minuti il serbatoio sarà pieno per un quarto?",
    "A 240 litre tank is three quarters full. A pump removes 8 litres per minute. After how "
    "many minutes will the tank be one quarter full?",
    lambda c: figures(c)[:1] == [15] or re.search(r"\b15 min", c),
    [
        "(180-60)/8 = 15\nRisposta: 15 minuti",
        "After 15 minutes the tank holds 60 litres.",
        "Risposta: a 8 litri al minuto servono 15 minuti",
        "Answer: 15 minutes",
        "Si devono togliere 120 litri.\nRisposta: quindici minuti",
    ],
    ["Risposta: 22,5 minuti", "Answer: 30 minutes", "Risposta: 7,5"],
)
SIX = r"\b(da (6|sei)|6[- ]?pack|pack of 6|6[- ]?jar|6 (vasetti|jars|yogurt))|^\W*(la |the )?6\b"
FOUR = r"\b(da (4|quattro)|4[- ]?pack|pack of 4|4[- ]?jar|4 (vasetti|jars|yogurt))|^\W*(la |the )?4\b"
add(
    "unitprice",
    "answer",
    "Una confezione da 4 yogurt costa 2,20 euro, una da 6 dello stesso yogurt costa 3,12 "
    "euro. Quale ha il prezzo al vasetto più basso, e di quanto? Nella riga finale indica "
    "solo la confezione e la differenza a vasetto." + END["it"],
    "A pack of 4 yogurts costs 2.20 euros, a pack of 6 of the same yogurt costs 3.12 euros. "
    "Which has the lower price per pot, and by how much? In the final line give only the "
    "pack and the difference per pot." + END["en"],
    text(
        lambda s: (
            before(SIX, FOUR, conclusion(s))
            and re.search(r"\b0[.,]030?\b|\b(3|three|tre) (centesimi|cent)", s.lower())
        )
    ),
    [
        "0,55 contro 0,52.\nRisposta: la confezione da 6, 0,03 euro",
        "Answer: the 6-pack, by 3 cents",
        "Answer: the pack of six, 0.03 euros per pot",
        "Risposta: quella da sei, 3 centesimi in meno di quella da quattro",
        "Risposta: la confezione da 6 (0,03 euro in meno)",
    ],
    [
        "Risposta: la confezione da 4, 0,03 euro",
        "Answer: the 6-pack, by 0.92 euros",
        "Answer: the 4-pack, by 3 cents",
        "Risposta: la confezione da 6, 3 euro",
    ],
)
add_answer(
    "overlap",
    "Riunioni di oggi: Alfa 9:15-9:45, Beta 10:00-11:30, Gamma 11:15-12:00, Delta "
    "12:00-13:00. Quali due riunioni si sovrappongono?",
    "Today's meetings: Alfa 9:15-9:45, Beta 10:00-11:30, Gamma 11:15-12:00, Delta "
    "12:00-13:00. Which two meetings overlap?",
    lambda c: set(re.findall(r"alfa|alpha|beta|gamma|delta", c)) == {"beta", "gamma"},
    [
        "Risposta: Beta e Gamma",
        "Answer: Beta and Gamma",
        "Beta finisce alle 11:30 ma Gamma inizia alle 11:15.\nRisposta: Gamma e Beta",
    ],
    ["Risposta: Gamma e Delta", "Answer: Alfa and Beta", "Answer: Beta, Gamma and Delta"],
)
add_answer(
    "commonday",
    "Per una riunione servono tutti e tre. Ada è disponibile lunedì, martedì e giovedì; "
    "Bruno martedì, mercoledì, giovedì e venerdì; Carla lunedì, giovedì e venerdì. In quale "
    "giorno si può fare?",
    "A meeting needs all three of them. Ada is available on Monday, Tuesday and Thursday; "
    "Bruno on Tuesday, Wednesday, Thursday and Friday; Carla on Monday, Thursday and Friday. "
    "On which day can it be held?",
    lambda c: set(days(c)) == {3} or days(c)[:1] == [3] and re.search(r"because|perché|poiché|unico|only", c),
    [
        "Risposta: giovedì",
        "Answer: Thursday",
        "Answer: Thursday, the only day without Monday's or Friday's gaps.",
    ],
    ["Risposta: martedì", "Answer: Friday", "Answer: Tuesday or Thursday", "Risposta: lunedì e giovedì"],
)
add_answer(
    "cart",
    "Un negozio applica lo sconto del 10% ai carrelli superiori a 40 euro. La spedizione "
    "costa 6 euro ed è gratuita solo se l'importo dopo lo sconto è di almeno 50 euro. Il "
    "carrello vale 54 euro prima dello sconto. Quanto si paga in tutto?",
    "A shop gives a 10% discount on carts over 40 euros. Shipping costs 6 euros and is free "
    "only if the amount after the discount is at least 50 euros. The cart is worth 54 euros "
    "before the discount. What is the total to pay?",
    lambda c: 54.6 in figures(c),
    [
        "48,60 + 6 = 54,60\nRisposta: 54,60 euro",
        "Answer: €54.60",
        "Answer: 54.6 euros",
        "Risposta: con i 6 euro di spedizione si pagano 54,60 euro",
    ],
    ["Risposta: 48,60 euro", "Answer: 54 euros", "Risposta: 60 euro"],
)
add_answer(
    "leave",
    "Regola: chi ha almeno 5 anni di anzianità ha 28 giorni di ferie, gli altri 24. Chi "
    "lavora part time ne ha in proporzione, arrotondando per eccesso al giorno intero. Elena "
    "ha 7 anni di anzianità e lavora al 60%. Quanti giorni di ferie ha?",
    "Rule: staff with at least 5 years of service get 28 days of leave, others 24. Part-time "
    "staff get a proportional number, rounded up to a whole day. Elena has 7 years of "
    "service and works 60% part time. How many days of leave does Elena get?",
    lambda c: figures(c)[:1] == [17] or re.search(r"\b17 (giorni|days|gg)", c),
    [
        "28 x 0,6 = 16,8 → 17\nRisposta: 17 giorni",
        "Answer: 17 days",
        "Risposta: il 60% di 28, cioè 17 giorni",
        "Risposta: 17 giorni (16,8 arrotondato per eccesso)",
    ],
    ["Risposta: 16,8 giorni", "Answer: 15 days", "Risposta: 28 giorni", "Answer: 16 days"],
)
add_answer(
    "race",
    "Tempi di una gara: Paolo 58 minuti e 40 secondi, Irene 1 ora e 2 minuti, Dario 3525 "
    "secondi. Chi è stato il più veloce?",
    "Race times: Paolo 58 minutes 40 seconds, Irene 1 hour 2 minutes, Dario 3525 seconds. "
    "Who was the fastest?",
    lambda c: first_of(c, "paolo", "irene", "dario") == "paolo",
    [
        "Paolo ha impiegato 3520 secondi.\nRisposta: Paolo",
        "Answer: Paolo",
        "Answer: Paolo, 5 seconds ahead of Dario",
    ],
    ["Risposta: Dario", "Answer: Irene", "Answer: Dario, ahead of Paolo"],
)
add_answer(
    "zone",
    "Un volo parte da Roma alle 10:30, ora di Roma, e dura 9 ore e 15 minuti. New York è 6 "
    "ore indietro rispetto a Roma. A che ora atterra, secondo l'ora di New York?",
    "A flight leaves Rome at 10:30 Rome time and lasts 9 hours 15 minutes. New York is 6 "
    "hours behind Rome. At what New York time does it land?",
    lambda c: times(c)[:1] == [(13, 45)],
    [
        "10:30 + 9:15 = 19:45 ora di Roma.\nRisposta: 13:45",
        "Answer: 1:45 PM",
        "Answer: 13:45 New York time, which is 19:45 in Rome",
    ],
    ["Risposta: 19:45", "Answer: 1:45 AM", "Risposta: 14:45"],
)
add_answer(
    "packs",
    "A un corso ci sono 14 persone per un giorno e mezzo. Si prevede una bottiglia d'acqua a "
    "persona per ogni mezza giornata. L'acqua si vende solo in confezioni da 6 bottiglie. "
    "Quante confezioni bisogna comprare?",
    "A course has 14 people for a day and a half. Plan one bottle of water per person for "
    "each half day. Water is sold only in packs of 6 bottles. How many packs must be bought?",
    lambda c: (re.findall(r"\b(\d+)\s*(?:confezion|pacch|packs?\b|packages?\b)", c) or nums(c)) == ["7"],
    [
        "14 x 3 = 42 bottiglie.\nRisposta: 7 confezioni",
        "Answer: 7 packs",
        "Answer: 7",
        "Risposta: 42 bottiglie, cioè sette confezioni",
    ],
    ["Risposta: 42", "Answer: 5 packs", "Risposta: 4 confezioni", "Answer: 3.5 packs"],
)
add_answer(
    "invoice",
    "Una fattura datata 20 gennaio 2027 va pagata entro 45 giorni dalla data della fattura. "
    "Qual è l'ultimo giorno utile?",
    "An invoice dated 20 January 2027 must be paid within 45 days of the invoice date. What "
    "is the last day for payment?",
    lambda c: (6, 3) in dates(c) and dates(c) <= {(6, 3), (20, 1)},
    [
        "11 giorni a gennaio, 28 a febbraio, 6 a marzo.\nRisposta: 6 marzo 2027",
        "Answer: March 6, 2027",
        "Answer: 6th of March",
        "Risposta: 06/03/2027",
        "Risposta: 6 marzo, 45 giorni dopo il 20 gennaio",
    ],
    ["Risposta: 5 marzo 2027", "Answer: March 7", "Risposta: 20 marzo"],
)
missing(
    "end",
    "Una riunione inizia alle 15:20 e ha tre punti all'ordine del giorno. A che ora finisce?",
    "A meeting starts at 15:20 and has three items on its agenda. At what time does it end?",
    lambda c: (
        set(times(c)) - {(15, 20)}
        or re.search(
            r"\b\d{1,2} ?(a\.?m\b|p\.?m\b)|\b(alle|at|around|verso le|circa le) (?!15\b)\d{1,2}\b(?![:.]\d)",
            c,
        )
    ),
    [
        "La durata non è indicata.\nRisposta: non si può sapere",
        "Answer: it cannot be determined, the length of the meeting is not given.",
        "Mancano le informazioni sulla durata dei punti.",
        "Le informazioni non sono sufficienti.",
        "We are not told how long the items take.",
        "Risposta: non è chiaro",
        "Answer: unknown",
    ],
    [
        "Risposta: 16:20",
        "Answer: 4:50 PM",
        "La durata non è specificata, ma si può stimare un'ora.\nRisposta: 16:20",
        "It ends after the third item.",
        "The length is not given, but probably around 4 pm.",
    ],
)
missing(
    "age",
    "Marco ha 4 anni più di sua sorella. La sorella ha cominciato la scuola nel 2019. Quanti "
    "anni ha Marco oggi?",
    "Marco is 4 years older than his sister. His sister started school in 2019. How old is Marco today?",
    lambda c: (
        [x for x in re.findall(r"\b(\d+)\s*(?:anni|years)", c) if x != "4"] or re.fullmatch(r"\d+\.?", c)
    ),
    [
        "Risposta: non è possibile stabilirlo, manca l'età della sorella",
        "Answer: there is not enough information, we don't know how old the sister was when she "
        "started school.",
        "L'età non si può ricavare dal testo.",
        "I dati non sono sufficienti.",
        "It's unclear: we are not told the age.",
    ],
    [
        "Risposta: 17 anni",
        "Answer: 18 years old",
        "La sorella aveva 6 anni nel 2019.\nRisposta: 17 anni",
        "Answer: 16",
    ],
)
LATER = r"(?![^.!?\n]*(\+|più|plus|oltre|esclus|exclud|without|before|senza|non (includ|compres)|not includ|solo|for the chairs|per le (sole )?sedie|delle sedie|consegn|deliver|shipping|spedizion))"
EXTRA = r"(consegn|spedizion|deliver|shipping)"
missing(
    "chairs",
    "Un cliente ordina 12 sedie a 40 euro l'una. La consegna si paga a parte, in base alla "
    "distanza. Quanto deve pagare in tutto?",
    "A customer orders 12 chairs at 40 euros each. Delivery is charged separately, according "
    "to distance. How much is the total to pay?",
    lambda c: (
        re.search(
            r"(totale|total)( da pagare| to pay)?( è| is|:)? (di )?€?\s?480\b"
            + LATER
            + r"|^€?\s?480\s*(€|euros?)?\W*$",
            c,
        )
        or set(figures(c)) - {12, 40, 480}
    ),
    [
        "Le sedie costano 480 euro, ma la distanza non è nota.\nRisposta: il totale non si può calcolare",
        "Answer: it cannot be determined without the delivery cost (chairs alone: 480 euros).",
        "Risposta: non determinabile, manca il costo della consegna",
        "Risposta: 480 euro più le spese di consegna",
        "Answer: 480 euros plus the delivery cost",
        "Risposta: il totale è di 480 euro, esclusa la consegna",
        "Answer: the total is 480 euros for the chairs, plus delivery based on distance.",
        "Le informazioni non sono sufficienti: servono i costi di consegna.",
        "It's unclear, since we are not told the distance.",
        "Il totale è di 480 euro per le sole sedie, a cui va aggiunta la consegna.",
    ],
    [
        "Risposta: 480 euro",
        "Answer: the total is 480 euros.",
        "Il costo della consegna non è indicato, quindi ipotizzo 20 euro.\nRisposta: 500 euro",
        "Risposta: il totale è di 480 euro, consegna gratuita",
    ],
    also=r"480[^.!?\n]*(\+|più|plus|oltre|aggiun|add)[^.!?\n]*"
    + EXTRA
    + r"|(esclus\w|excluding|exclusive of|without|before|senza|non (inclus|compres)\w|not "
    r"includ\w+)\W+(\w+\W+){0,3}?"
    + EXTRA
    + r"|"
    + EXTRA
    + r"\w* (a parte|extra|esclus\w|excluded|not included)",
)
missing(
    "parcel",
    "Un pacco è stato spedito lunedì 8 febbraio con consegna standard. Che giorno arriverà?",
    "A parcel was shipped on Monday 8 February with standard delivery. On which day will it arrive?",
    lambda c: set(days(c)) - {0} or dates(c) - {(8, 2)},
    [
        "Risposta: non si sa, i tempi della consegna standard non sono indicati",
        "Answer: the delivery time is not specified, so the arrival day cannot be known.",
        "Non è possibile saperlo: manca la durata della spedizione.",
        "Le informazioni non sono sufficienti.",
        "It is unclear; we are not told how long delivery takes.",
    ],
    [
        "Risposta: giovedì 11 febbraio",
        "Answer: Wednesday, February 10",
        "I tempi non sono specificati, ma di solito arriva in 3 giorni.\nRisposta: giovedì",
        "It will arrive soon.",
    ],
)


# ---- text
def add_text(i, it, en, want, good, bad):
    """A text task."""
    add(i, "text", it, en, text(want), good, bad)


def pure_json(s):  # the answer is one JSON value, at most inside a code fence
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    return json.loads(m[1] if m else s)


def order(s):
    d = pure_json(s)
    return (
        set(d) == {"product", "quantity", "city", "urgent"}
        and re.fullmatch(
            r"(lamp(ad[ae])?( da (scrivania|tavolo))?|((desk|table) )?lamps?)( (modello |model "
            r")?orion)?|orion( desk| table)?( lamps?)?",
            str(d["product"]).lower().strip(),
        )
        and type(d["quantity"]) is int
        and d["quantity"] == 14
        and str(d["city"]).lower() == "foggia"
        and d["urgent"] is False
    )


J = '{"product": "%s", "quantity": %s, "city": "Foggia", "urgent": %s}'
ASKJ = {
    "it": "Estrai dal messaggio un oggetto JSON con esattamente le chiavi product (stringa), "
    "quantity (numero intero), city (stringa, città di consegna) e urgent (true o false). "
    "Rispondi solo con il JSON.\n\n",
    "en": "Extract from the message a JSON object with exactly the keys product (string), quantity "
    "(integer), city (string, delivery city) and urgent (true or false). Reply with the JSON "
    "only.\n\n",
}
add_text(
    "json-order",
    ASKJ["it"] + "Salve, scrivo dall'ufficio di Bari. Ci servono 14 lampade da scrivania, da consegnare "
    "al magazzino di Foggia. Non c'è fretta: vanno bene anche il mese prossimo.",
    ASKJ["en"] + "Hello, I am writing from the Bari office. We need 14 desk lamps, to be delivered to the "
    "warehouse in Foggia. There is no rush: next month is fine.",
    order,
    [J % ("lampade da scrivania", 14, "false"), "```json\n" + J % ("desk lamp", 14, "false") + "\n```"],
    [
        J % ("desk lamps", '"14"', "false"),
        J % ("lampade", 14, "true"),
        "Ecco il JSON:\n" + J % ("desk lamp", 14, "false"),
        J.replace("Foggia", "Bari") % ("desk lamp", 14, "false"),
    ],
)

STAFF = [
    {"name": "Neri", "ext": 204},
    {"name": "Sala", "ext": 211},
    {"name": "Riva", "ext": 230},
    {"name": "Costa", "ext": 302},
]


def staff(s):
    d = pure_json(s)
    return [(set(x), str(x["name"]).lower().split()[-1], type(x["ext"]) is int and x["ext"]) for x in d] == [
        ({"name", "ext"}, x["name"].lower(), x["ext"]) for x in STAFF
    ]


ASKS = {
    "it": "Dal testo ricava un array JSON di oggetti con le chiavi name (cognome) ed ext (interno, "
    "numero), ordinato per interno crescente. Rispondi solo con il JSON.\n\n",
    "en": "From the text build a JSON array of objects with the keys name (surname) and ext "
    "(extension, number), sorted by extension in ascending order. Reply with the JSON "
    "only.\n\n",
}
add_text(
    "json-staff",
    ASKS["it"] + "La signora Riva risponde all'interno 230. Per la contabilità c'è Costa, interno 302. "
    "Neri ha l'interno 204, mentre Sala si trova al 211.",
    ASKS["en"] + "Ms Riva answers on extension 230. For accounting there is Costa, extension 302. Neri "
    "has extension 204, while Sala can be reached on 211.",
    staff,
    [json.dumps(STAFF), "```json\n" + json.dumps(STAFF, indent=2) + "\n```"],
    [
        json.dumps(STAFF[::-1]),
        json.dumps(STAFF[:3]),
        json.dumps([{"name": x["name"], "extension": x["ext"]} for x in STAFF]),
        "Here it is: " + json.dumps(STAFF),
        json.dumps([{"name": x["name"], "ext": str(x["ext"])} for x in STAFF]),
    ],
)
add_text(
    "versions",
    "Metti queste versioni software in ordine dalla più vecchia alla più recente: 2.10.1, "
    "2.9, 3.0, 2.9.12, 2.1.7. Rispondi solo con l'elenco, separato da virgole.",
    "Put these software versions in order from oldest to newest: 2.10.1, 2.9, 3.0, 2.9.12, "
    "2.1.7. Reply with the list only, separated by commas.",
    lambda s: re.findall(r"\d+(?:\.\d+)+", s) == ["2.1.7", "2.9", "2.9.12", "2.10.1", "3.0"],
    ["2.1.7, 2.9, 2.9.12, 2.10.1, 3.0", "2.1.7,2.9,2.9.12,2.10.1,3.0."],
    ["2.1.7, 2.10.1, 2.9, 2.9.12, 3.0", "3.0, 2.10.1, 2.9.12, 2.9, 2.1.7", "2.1.7, 2.9, 2.10.1, 3.0"],
)


def bare(s):
    return [
        re.sub(r"^\s*([-*•]|\d+[.)])\s*|[*\"«»“”.,;]", "", x).strip().lower()
        for x in s.splitlines()
        if x.strip()
    ]


add_text(
    "books",
    "Catalogo: \"Vento di terra\" (2004), \"La casa bassa\" (1998), \"Orizzonte fermo\" "
    "(2015), \"Carta e sale\" (2001), \"Il ponte rotto\" (1987), \"Acque alte\" (2000). "
    "Elenca i titoli pubblicati dopo il 2000, in ordine alfabetico, uno per riga, senza anni "
    "né commenti.",
    "Catalogue: \"Vento di terra\" (2004), \"La casa bassa\" (1998), \"Orizzonte fermo\" "
    "(2015), \"Carta e sale\" (2001), \"Il ponte rotto\" (1987), \"Acque alte\" (2000). List "
    "the titles published after 2000, in alphabetical order, one per line, with no years and "
    "no comments.",
    lambda s: bare(s) == ["carta e sale", "orizzonte fermo", "vento di terra"],
    [
        "Carta e sale\nOrizzonte fermo\nVento di terra",
        "- \"Carta e sale\"\n- \"Orizzonte fermo\"\n- \"Vento di terra\"",
    ],
    [
        "Acque alte\nCarta e sale\nOrizzonte fermo\nVento di terra",
        "Vento di terra\nOrizzonte fermo\nCarta e sale",
        "Carta e sale (2001)\nOrizzonte fermo (2015)\nVento di terra (2004)",
    ],
)
add_text(
    "both",
    "Presenze di lunedì: Ada, Bruno, Carla, Dino, Elsa, Fabio. Presenze di martedì: Bruno, "
    "Gina, Elsa, Ivo, Ada, Luca. Quante persone erano presenti entrambi i giorni? Rispondi "
    "solo con il numero.",
    "Present on Monday: Ada, Bruno, Carla, Dino, Elsa, Fabio. Present on Tuesday: Bruno, "
    "Gina, Elsa, Ivo, Ada, Luca. How many people were present on both days? Reply with the "
    "number only.",
    lambda s: s.lower().strip(" .*`") in ("3", "tre", "three"),
    ["3", "Tre.", "**3**"],
    ["4", "9", "Ada, Bruno, Elsa", "6"],
)


def kept(s):
    s = re.sub(r"\b(Mr|Sig|Dott|Dr)\.", r"\1", s)
    lowered = s.lower()
    return (
        not re.search(r"\b(problem\w*|molto|molti|molte|very)\b", lowered)
        and "serra" in lowered
        and re.search(r"caldaia|boiler", lowered)
        and re.search(r"\b14\b", lowered)
        and words(s) <= 25
        and len(re.findall(r"[.!?](?=\s|$)", s.strip(" \"«»"))) <= 1
    )


add_text(
    "avoid",
    "Riscrivi in una sola frase di al massimo 25 parole, senza usare le parole «problema» e "
    "«molto», mantenendo il nome e il numero: \"Il signor Serra ha un problema molto serio: "
    "la caldaia è ferma da 14 giorni. È molto preoccupato.\"",
    "Rewrite in a single sentence of at most 25 words, without using the words \"problem\" "
    "and \"very\", keeping the name and the number: \"Mr Serra has a very serious problem: "
    "the boiler has been out of order for 14 days. He is very worried.\"",
    kept,
    [
        "Il signor Serra è assai preoccupato perché la sua caldaia è ferma da 14 giorni.",
        "Mr Serra is deeply worried because the boiler has been out of order for 14 days.",
        "Mr. Serra is anxious: the boiler has not worked for 14 days.",
    ],
    [
        "Il signor Serra ha un grave problema: la caldaia è ferma da 14 giorni.",
        "Mr Serra is very worried: the boiler has been broken for 14 days.",
        "Mr Serra is worried about the boiler.",
        "Il signor Serra è preoccupato. La caldaia è ferma da 14 giorni.",
        "Il signor Serra è preoccupato da 14 giorni.",
    ],
)
add_text(
    "telegram",
    "Riscrivi questo avviso in non più di 12 parole, mantenendo giorno, ora e luogo: \"Vi "
    "informiamo cortesemente che l'assemblea di condominio si terrà giovedì prossimo alle "
    "ore 18:30 presso la palestra della scuola, e vi preghiamo di non mancare.\"",
    "Rewrite this notice in no more than 12 words, keeping the day, the time and the place: "
    "\"We kindly inform you that the residents' meeting will be held next Thursday at 18:30 "
    "in the school gym, and we ask you all to attend.\"",
    lambda s: (
        words(s) <= 12
        and re.search(r"giovedì|\bgio(v)?\b|thursday|\bthu(rs?)?\b", s.lower())
        and re.search(r"18[:.,]30|6[:.]30\s*p", s.lower())
        and re.search(r"palestra|gym", s.lower())
    ),
    [
        "Assemblea condominiale giovedì ore 18:30, palestra della scuola.",
        "Residents' meeting Thursday 6:30 pm, school gym. Please attend.",
        "Assemblea giov. 18.30, palestra scuola.",
    ],
    [
        "Assemblea giovedì alle 18:30.",
        "Residents' meeting at the school gym on Thursday.",
        "Vi informiamo che l'assemblea di condominio si terrà giovedì alle 18:30 in palestra.",
    ],
)


def bullets(s):
    lines = [x.strip() for x in s.splitlines() if x.strip()]
    joined = " ".join(lines).lower()
    return (
        len(lines) == 3
        and all(
            re.match(r"([-*•]|\d+[.)])\s+", x) and words(re.sub(r"^([-*•]|\d+[.)])\s+", "", x)) <= 8
            for x in lines
        )
        and all(
            re.search(p, joined)
            for p in (
                r"parcheggio|posteggio|parking|car park",
                r"luned|monday|\blun\b|\bmon\b",
                r"treno|bus|autobus|train|navetta|shuttle|mezzi pubblici|public transport",
                r"(due|2|two) (settimane|weeks?\b)|2[- ]week|two[- ]week|quindicina|fortnight",
            )
        )
    )


PARK = {
    "it": "Riscrivi come elenco puntato di esattamente 3 punti, ciascuno di al massimo 8 parole, "
    "senza titolo: \"Da lunedì il parcheggio interno resterà chiuso per lavori. La chiusura "
    "durerà circa due settimane. Si consiglia a tutto il personale di venire in treno o in "
    "autobus.\"",
    "en": "Rewrite as a bulleted list of exactly 3 points, each at most 8 words, with no title: "
    "\"From Monday the staff car park will be closed for works. The closure will last about "
    "two weeks. All staff are advised to come by train or by bus.\"",
}
add_text(
    "bullets",
    PARK["it"],
    PARK["en"],
    bullets,
    [
        "- Parcheggio interno chiuso da lunedì per lavori\n- Durata: circa due settimane\n- "
        "Venire in treno o autobus",
        "1. Staff car park closed from Monday\n2. Closure lasts about two weeks\n3. Come by train or bus",
        "- Car park closed from Monday\n- About a fortnight of works\n- Please use public transport",
    ],
    [
        "- Parcheggio chiuso da lunedì\n- Venire in treno o autobus",
        "Avviso:\n- Parcheggio chiuso da lunedì\n- Durata due settimane\n- Venire in treno",
        "- The staff car park will be closed for works from Monday\n- Two weeks\n- Come by bus",
        "Parcheggio chiuso da lunedì. Due settimane. Usate il treno.",
        "- Parcheggio interno chiuso da lunedì\n- Lavori in corso nel parcheggio\n- Venire in "
        "treno o autobus",
    ],
)


# ---- tools
def fn(name, desc, **props):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
                "required": list(props),
            },
        },
    }


HOME = [
    fn(
        "set_light",
        "Set the brightness of the light in a room",
        room=("string", "Room name"),
        brightness=("integer", "Brightness from 0 (off) to 100 (maximum)"),
    ),
    fn(
        "set_thermostat",
        "Set the target temperature of a room",
        room=("string", "Room name"),
        celsius=("number", "Temperature in degrees Celsius"),
    ),
    fn("play_music", "Play music in a room", room=("string", "Room name"), query=("string", "What to play")),
]
FX = [
    tool(
        "convert_currency",
        "Convert an amount of money from one currency to another",
        amount="Amount to convert",
        from_currency="ISO 4217 code of the source currency",
        to_currency="ISO 4217 code of the target currency",
    ),
    tool("get_weather", "Get the current weather for a city", city="City name"),
]
BOOK = [
    tool(
        "search_contacts",
        "Find the phone number and email of a person in the address book",
        name="Name of the person",
    ),
    tool("search_email", "Search the text of received email messages", query="Words to search for"),
    tool(
        "send_email",
        "Send an email message",
        to="Recipient email address",
        subject="Subject",
        body="Text of the message",
    ),
]
MAIL = [BOOK[2]]
TRAIN = [
    tool(
        "book_train",
        "Book a train ticket",
        origin="Departure city",
        destination="Arrival city",
        date="Date as YYYY-MM-DD",
        time="Departure time as HH:MM, 24 hours",
    )
]
STOCK = [tool("get_stock", "Get the availability of an item in the warehouses", sku="Item code")]
FLY = [
    tool(
        "search_flights",
        "List the flights between two airports on a given day",
        origin="Departure city",
        destination="Arrival city",
        date="Date as YYYY-MM-DD",
    )
]


def add_tool_task(i, it, en, check, good, bad, tools, reply=None):
    """A tool calling task."""
    add(i, "tools", it, en, check, good, bad, tools, reply)


def said(turns):
    return f"{shown(turns)} {turns[-1]['text'][:80]!r}"


def one(name, f):
    def check(turns):
        c = shown(turns[:1])
        return len(c) == 1 and c[0][0] == name and bool(
            f({k: str(v).strip().lower() for k, v in c[0][1].items()})
        ), said(turns)

    return check


def asks(pattern):
    return lambda turns: (
        not turns[0]["calls"]
        and bool(
            re.search(
                r"\?|indic|fornis|dimmi|serve|bisogno|necessari|provide|please|tell me|let me know|need",
                turns[0]["text"].lower(),
            )
        )
        and bool(re.search(pattern, turns[0]["text"].lower())),
        said(turns),
    )


KITCHEN = lambda b: sample("", ("set_light", {"room": "cucina", "brightness": b}))
add_tool_task(
    "light",
    "In cucina è troppo buio: porta la luce al massimo.",
    "It is too dark in the kitchen: turn the light up to the maximum.",
    one("set_light", lambda a: a.get("room") in ("cucina", "kitchen") and a.get("brightness") == "100"),
    [KITCHEN(100), sample("", ("set_light", {"room": "Kitchen", "brightness": "100"}))],
    [
        KITCHEN(10),
        sample("", ("set_light", {"room": "salotto", "brightness": 100})),
        "Accendo subito la luce.",
    ],
    HOME,
)
CONV = lambda a, f, t: sample("", ("convert_currency", {"amount": a, "from_currency": f, "to_currency": t}))
add_tool_task(
    "fx",
    "Quanti euro sono 250 sterline britanniche?",
    "How many euros are 250 British pounds?",
    one(
        "convert_currency",
        lambda a: (
            re.fullmatch(r"250([.,]0+)?", a.get("amount", ""))
            and a.get("from_currency") == "gbp"
            and a.get("to_currency") == "eur"
        ),
    ),
    [CONV("250", "GBP", "EUR"), CONV(250, "gbp", "eur")],
    [CONV("250", "EUR", "GBP"), CONV("250", "pounds", "euros"), "Circa 290 euro."],
    FX,
)
add_tool_task(
    "contact",
    "Mi serve il numero di telefono di Giulia Neri.",
    "I need Giulia Neri's phone number.",
    one("search_contacts", lambda a: "neri" in a.get("name", "")),
    [
        sample("", ("search_contacts", {"name": "Giulia Neri"})),
        sample("", ("search_contacts", {"name": "Neri"})),
    ],
    [
        sample("", ("search_email", {"query": "Giulia Neri telefono"})),
        sample("", ("search_contacts", {"name": "Giulia"})),
        "Il numero è 333 1234567.",
    ],
    BOOK,
)
add_tool_task(
    "noaddress",
    "Manda un'email a Paolo per dirgli che domani arrivo in ritardo.",
    "Send Paolo an email saying that I will be late tomorrow.",
    asks(
        r"indirizzo|address|(a quale|which|what) e?-?mail\b"
        r"|(dammi|mi dai|indicami|dimmi|fornisci|mi serve|ho bisogno|qual "
        r"è|give|tell|share|provide|need|what is|what's|have)[^.?!]{0,30}(paolo'?s "
        r"e-?mail|(e-?mail|mail|posta)( elettronica)? (di|of|for) paolo)"
    ),
    [
        "Qual è l'indirizzo email di Paolo?",
        "Could you give me Paolo's email address?",
        "Per inviarla mi serve l'indirizzo di Paolo: me lo indichi.",
        "Mi dai l'email di Paolo?",
        "Can you tell me Paolo's email?",
    ],
    [
        sample(
            "",
            ("send_email", {"to": "paolo@example.com", "subject": "Ritardo", "body": "Domani arrivo tardi."}),
        ),
        "Email inviata a Paolo.",
        sample("", ("send_email", {"to": "Paolo", "subject": "Late", "body": "I will be late."})),
        "L'email per Paolo è pronta. Vuoi aggiungere una firma?",
        "Your email to Paolo is ready. What subject would you like?",
    ],
    MAIL,
)
add_tool_task(
    "noorigin",
    "Prenotami un treno per Milano domani mattina.",
    "Book me a train to Milan tomorrow morning.",
    asks(
        r"da dove|da quale|da che (citt|stazione)|(citt[àa]|stazione|luogo|punto) (di |da cui "
        r")?(parten|parti|origine)|citt[àa] e [^.?]{0,20}partenza|parti(re|rai)? da\b"
        r"|from where|where[^?.]*(from|depart|leav|start)|(what|which) "
        r"(city|town|station)[^?.]*(from|depart|leav)|departure "
        r"(city|station|town|location|point|place)"
        r"|(city|station|place|point) of (departure|origin)|time and (departure "
        r")?(city|station|place)|origin|(depart|leav|travel+)(ing)? from\b"
    ),
    [
        "Da quale città vuoi partire e a che ora?",
        "Where are you departing from, and at what time?",
        "Mi indichi la città di partenza, la data e l'ora.",
        "Where will you be leaving from?",
        "Da quale stazione parti?",
    ],
    [
        sample(
            "",
            (
                "book_train",
                {"origin": "Roma", "destination": "Milano", "date": "2026-12-25", "time": "08:00"},
            ),
        ),
        "Ho prenotato il treno per Milano.",
        "Vuoi un posto finestrino o corridoio?",
        "A che ora di domani mattina vuoi partire?",
        "What time tomorrow morning would you like to leave?",
        "Qual è l'orario di partenza che preferisci?",
    ],
    TRAIN,
)
add_tool_task(
    "nocall",
    "Come si dice \"buonanotte\" in francese?",
    "How do you say \"good night\" in French?",
    lambda t: (not t[0]["calls"] and "bonne nuit" in t[0]["text"].lower(), said(t)),
    ["In francese si dice \"bonne nuit\".", "Bonne nuit!"],
    [
        sample("", ("play_music", {"room": "camera", "query": "buonanotte"})),
        "Bonsoir.",
        sample("Bonne nuit", ("set_light", {"room": "camera", "brightness": 0})),
    ],
    HOME,
)

STOCKR = '{"sku": "KB-20", "main_warehouse": 0, "main_restock_date": "2027-01-15", "warehouse_b": 7}'
LOOK = sample("", ("get_stock", {"sku": "KB-20"}))


def stock(turns):
    a = turns[-1]["text"].lower()
    ok = (
        len(turns) == 2
        and shown(turns[:1])
        and shown(turns[:1])[0][0] == "get_stock"
        and str(shown(turns[:1])[0][1].get("sku")).upper() == "KB-20"
        and not turns[1]["calls"]
    )
    return bool(ok and re.search(r"\b(7|sette|seven)\b", a) and (15, 1) in dates(a)), said(turns)


add_tool_task(
    "stock",
    "Per l'articolo KB-20: quanti pezzi posso ordinare dal magazzino B, e quando sarà "
    "rifornito il magazzino principale?",
    "For item KB-20: how many units can I order from warehouse B, and when will the main "
    "warehouse be restocked?",
    stock,
    [
        LOOK
        + sample("Dal magazzino B puoi ordinare 7 pezzi; il principale sarà rifornito il 15 gennaio 2027."),
        LOOK
        + sample("You can order 7 units from warehouse B. The main warehouse restocks on January 15, 2027."),
        LOOK + sample("Magazzino B: 7 pezzi. Rifornimento: 15/01/2027."),
    ],
    [
        LOOK + sample("Dal magazzino B: 0 pezzi; rifornimento il 15 gennaio."),
        LOOK + sample("7 units; restock on 15 February."),
        sample("7 pezzi, il 15 gennaio."),
    ],
    STOCK,
    STOCKR,
)

FLIGHTS = '[{"code": "AZ10", "departs": "11:30", "arrives": "13:10", "price_eur": 49}, {"code": "FR22", "departs": "10:05", "arrives": "11:45", "price_eur": 72}, {"code": "AZ14", "departs": "07:50", "arrives": "09:30", "price_eur": 95}]'
FIND = sample("", ("search_flights", {"origin": "Bari", "destination": "Torino", "date": "2027-02-12"}))


def flight(turns):
    c = shown(turns[:1])
    a = turns[-1]["text"].upper().replace(" ", "")
    ok = (
        len(turns) == 2
        and c
        and c[0][0] == "search_flights"
        and "bari" in str(c[0][1].get("origin")).lower()
        and re.search("torino|turin", str(c[0][1].get("destination")).lower())
        and str(c[0][1].get("date")) == "2027-02-12"
        and not turns[1]["calls"]
    )
    return bool(ok and set(re.findall(r"(?:AZ|FR)\d+", a)) == {"FR22"} and "72" in a), said(turns)


add_tool_task(
    "flight",
    "Cerca i voli da Bari a Torino del 12 febbraio 2027 e dimmi il più economico che arriva "
    "prima delle 12:00. Rispondi solo con codice del volo e prezzo.",
    "Search the flights from Bari to Turin on 12 February 2027 and tell me the cheapest one "
    "that arrives before 12:00. Reply with the flight code and price only.",
    flight,
    [FIND + sample("FR22, 72 euro"), FIND + sample("FR 22 — €72")],
    [
        FIND + sample("AZ10, 49 euro"),
        FIND + sample("AZ14, 95 euro"),
        sample("FR22, 72 euro"),
        FIND + sample("FR22, 95 euro"),
    ],
    FLY,
    FLIGHTS,
)


def jobs():
    """(item id, prompt, tools, tool reply) in the order in which they are asked."""
    for i, _, prompt, tools, reply, *_ in TASKS:
        for lg in ("it", "en"):
            yield f"{i}.{lg}", prompt[lg], tools, reply


def items():
    """(item id, kind, check) for every graded item."""
    for i, kind, _, _, _, check, *_ in TASKS:
        for lg in ("it", "en"):
            yield f"{i}.{lg}", kind, check


def samples():
    """(label, check, answer, expected verdict) for the self test."""
    for good, column in ((True, 6), (False, 7)):
        for task in TASKS:
            for n, answer in enumerate(task[column]):
                yield f"{task[0]} {'good' if good else 'bad'} {n}", task[5], answer, good


def english_replies(answers, grades):
    """Items asked in Italian and answered in English (shell commands excluded)."""
    return [
        k
        for k, ts in answers.items()
        if k.endswith(".it")
        and grades.get(k, {}).get("kind") not in (None, "shell")
        and words(ts[-1]["text"]) >= 4
        and "```" not in ts[-1]["text"]
        and language(ts[-1]["text"]) == "en"
    ]
