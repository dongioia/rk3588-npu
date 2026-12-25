# SPDX-License-Identifier: MIT
"""Prompts of the calibration (CALIBRATION) and of the held-out tasks (HELD_OUT), in Italian and English.

The prompt text is part of the recipe: the calibration depends on it character by character, so it is
kept as it was, Italian included. Names and places in the prompts are invented. No prompt repeats a task
of the exams used to judge the result, and the 12 held-out shell tasks stay out of the calibration.
"""
import json
import random

# Shell tasks as (Italian, English). The last 12 are held out.
SHELL = [
    ("Mostra lo spazio occupato da ogni sottocartella di /var, in ordine crescente.",
     "Show the space used by each subfolder of /var, in ascending order."),
    ("Trova tutti i link simbolici rotti nella cartella corrente.",
     "Find all broken symbolic links in the current folder."),
    ("Sostituisci le tabulazioni con quattro spazi in main.c, modificando il file.",
     "Replace tabs with four spaces in main.c, editing the file in place."),
    ("Elenca i dieci processi che usano più CPU.", "List the ten processes using the most CPU."),
    ("Copia la cartella foto su un disco esterno montato in /mnt/usb mantenendo date e permessi.",
     "Copy the folder photos to an external disk mounted at /mnt/usb, keeping dates and permissions."),
    ("Mostra le righe che compaiono in a.txt ma non in b.txt.",
     "Show the lines that appear in a.txt but not in b.txt."),
    ("Unisci tutti i file .log in un solo file chiamato tutto.log.",
     "Join all .log files into a single file named all.log."),
    ("Mostra gli indirizzi IP unici presenti in accessi.log.",
     "Show the unique IP addresses found in access.log."),
    ("Cancella le righe vuote da elenco.txt.", "Delete the blank lines from list.txt."),
    ("Trasforma in minuscolo tutto il testo di titoli.txt.",
     "Convert all the text of titles.txt to lowercase."),
    ("Mostra quale processo ascolta sulla porta 8080.", "Show which process is listening on port 8080."),
    ("Estrai la cartella etc dall'archivio sistema.tar.xz in /tmp.",
     "Extract the folder etc from the archive system.tar.xz into /tmp."),
    ("Conta quante volte la parola timeout compare in server.log.",
     "Count how many times the word timeout occurs in server.log."),
    ("Mostra i file modificati nelle ultime due ore sotto /home.",
     "Show the files modified in the last two hours under /home."),
    ("Crea tre cartelle chiamate gen, feb e mar dentro 2026.",
     "Create three folders named jan, feb and mar inside 2026."),
    ("Mostra la prima e la terza colonna di /etc/passwd.",
     "Show the first and third fields of /etc/passwd."),
    ("Calcola la media dei numeri nella prima colonna di tempi.txt.",
     "Compute the average of the numbers in the first column of times.txt."),
    ("Segui in tempo reale il file app.log mostrando solo le righe con WARN.",
     "Follow the file app.log in real time, showing only lines with WARN."),
    ("Aggiungi il prefisso vecchio_ a tutti i file .bak.", "Add the prefix old_ to every .bak file."),
    ("Mostra la dimensione totale dei file .mp4 nella cartella video.",
     "Show the total size of the .mp4 files in the folder video."),
    ("Ordina voti.csv per la terza colonna numerica, dal più alto.",
     "Sort grades.csv by its third numeric column, highest first."),
    ("Riavvia il servizio nginx e mostra il suo stato.",
     "Restart the nginx service and show its status."),
    ("Rendi eseguibile solo per il proprietario il file avvio.sh.",
     "Make the file start.sh executable for its owner only."),
    ("Scarica i registri di sistema dell'ultima ora in ore.txt.",
     "Save the last hour of system logs to hour.txt."),
    ("Mostra le ultime 20 righe di errori.log in ordine inverso.",
     "Show the last 20 lines of errors.log in reverse order."),
    ("Elimina tutte le cartelle chiamate __pycache__ sotto il progetto.",
     "Remove every folder named __pycache__ under the project."),
    ("Mostra quante sessioni SSH sono aperte in questo momento.",
     "Show how many SSH sessions are open right now."),
    ("Dividi grande.csv in pezzi da 1000 righe.", "Split big.csv into pieces of 1000 lines."),
    ("Mostra le righe duplicate di nomi.txt una sola volta.",
     "Show each duplicated line of names.txt once."),
    ("Trova i file che appartengono all'utente root nella tua home.",
     "Find the files owned by root in your home folder."),
    ("Stampa il secondo campo di ogni riga di dati.tsv separato da tabulazioni.",
     "Print the second field of each line of data.tsv, which is tab separated."),
    ("Verifica che la somma sha256 di immagine.iso corrisponda a quella nel file immagine.iso.sha256.",
     "Check that the sha256 sum of image.iso matches the one in the file image.iso.sha256."),
    ("Mostra i cinque file più grandi sotto /opt.", "Show the five largest files under /opt."),
    ("Aggiungi il testo fine alla fine di ogni file .txt.",
     "Append the word end to the end of every .txt file."),
    ("Mostra la riga con il valore massimo nella seconda colonna di misure.txt.",
     "Show the line with the largest value in the second column of measures.txt."),
    ("Togli il permesso di lettura agli altri utenti sulla cartella privata e su tutto il contenuto.",
     "Remove read permission for other users on the folder private and everything in it."),
]

# More shell work, calibration only.
SHELL_MORE = [
    ("Mostra lo spazio libero su tutti i dischi in formato leggibile.",
     "Show free space on all disks in human readable form."),
    ("Comprimi il file dump.sql con zstd mantenendo l'originale.",
     "Compress the file dump.sql with zstd, keeping the original."),
    ("Mostra le variabili d'ambiente che iniziano per LANG.",
     "Show the environment variables that start with LANG."),
    ("Termina tutti i processi chiamati worker dell'utente corrente.",
     "Terminate every process named worker owned by the current user."),
    ("Mostra le differenze fra due cartelle, v1 e v2, senza il contenuto.",
     "Show which files differ between two folders, v1 and v2, without contents."),
    ("Elenca i pacchetti installati oggi leggendo il registro di pacman.",
     "List the packages installed today by reading the pacman log."),
    ("Mostra la temperatura di ogni zona termica in gradi.",
     "Print the temperature of every thermal zone in degrees."),
    ("Rimuovi i caratteri di ritorno a capo Windows da script.sh.",
     "Remove Windows carriage returns from script.sh."),
    ("Esegui backup.sh ogni notte alle 3 con cron.", "Run backup.sh every night at 3 with cron."),
    ("Mostra solo i nomi dei file senza estensione nella cartella documenti.",
     "Show only the file names without extension in the folder documents."),
    ("Numera le righe di poesia.txt.", "Number the lines of poem.txt."),
    ("Sposta tutti i PDF più vecchi di 30 giorni in archivio.",
     "Move all PDF files older than 30 days into archive."),
    ("Mostra il ramo git corrente e gli ultimi tre commit su una riga ciascuno.",
     "Show the current git branch and the last three commits, one line each."),
    ("Somma la dimensione in byte di tutti i file .jpg con awk.",
     "Sum the size in bytes of all .jpg files with awk."),
    ("Estrai il campo name da ogni oggetto dell'array in utenti.json.",
     "Extract the field name from each object of the array in users.json."),
    ("Attendi che l'host nas risponda al ping, poi stampa pronto.",
     "Wait until the host nas answers ping, then print ready."),
    ("Sostituisci ogni virgola con un punto e virgola in listino.csv scrivendo su un nuovo file.",
     "Replace every comma with a semicolon in prices.csv, writing to a new file."),
    ("Mostra i permessi in ottale di tutti i file della cartella bin.",
     "Show the octal permissions of all files in the folder bin."),
    ("Assegna la cartella siti e il contenuto all'utente web e al gruppo web.",
     "Give the folder sites and its contents to user web and group web."),
    ("Stampa le righe comprese fra INIZIO e FINE in relazione.txt.",
     "Print the lines between START and END in report.txt."),
]

# The 12 held-out shell tasks asked in free form: no fixed ending, other wording.
HELD_OUT_FREE = [
    (
        "Devo leggere errori.log dal fondo: come vedo le ultime 20 righe dalla più recente alla più "
        "vecchia?",
        "I read errors.log bottom up: how do I get its last 20 lines, newest first?",
    ),
    ("Il progetto è pieno di cartelle __pycache__. Con quale comando le elimino tutte?",
     "My project is littered with __pycache__ folders. What command deletes them all?"),
    ("Come scopro quante persone sono collegate in SSH a questa macchina adesso?",
     "How can I tell how many people are logged into this machine over SSH now?"),
    ("grande.csv è troppo lungo: mi serve spezzato ogni 1000 righe.",
     "big.csv is too long: I need it cut every 1000 lines."),
    ("In nomi.txt alcuni nomi sono ripetuti. Come vedo solo quelli ripetuti, una volta ciascuno?",
     "Some names in names.txt are repeated. How do I see just the repeated ones, once each?"),
    ("Sospetto che nella mia home ci siano file di root. Come li trovo?",
     "I suspect my home contains files that belong to root. How do I find them?"),
    ("dati.tsv usa le tabulazioni: come ottengo soltanto il secondo campo?",
     "data.tsv uses tabs: how do I get just the second field?"),
    ("Ho scaricato immagine.iso e il suo file .sha256. Come controllo che non sia rovinata?",
     "I downloaded image.iso with its .sha256 file. How do I check it is intact?"),
    ("Il disco è pieno e credo sia colpa di /opt. Quali sono i cinque file più grossi?",
     "The disk is full and I blame /opt. Which are its five biggest files?"),
    ("Vorrei che ogni file .txt finisse con la parola fine. Come lo faccio in un colpo solo?",
     "I want every .txt file to finish with the word end. How do I do that in one go?"),
    ("In misure.txt la seconda colonna contiene numeri. Quale riga ha il più alto?",
     "The second column of measures.txt holds numbers. Which line has the highest?"),
    (
        "La cartella privata non deve essere leggibile dagli altri utenti, contenuto compreso. Che "
        "comando uso?",
        "Other users must not be able to read the folder private or anything inside. Which command do I "
        "use?",
    ),
]

ONLY_COMMAND = (" Rispondi solo con il comando.", " Answer with the command only.")

WITH_REASONS = (" Spiega brevemente ogni opzione.", " Briefly explain each option.")

TOPICS_IT = (
    "la fotosintesi|il mutuo a tasso fisso|la raccolta differenziata|il ciclo dell'acqua|la pasta fatta in "
    "casa|le reti wireless|il contratto di affitto|la vaccinazione|l'inflazione|il Rinascimento|la "
    "manutenzione della bicicletta|il sonno dei bambini|i pannelli solari|la posta elettronica "
    "certificata|il primo soccorso|la lettura ad alta voce|i terremoti|il bilancio familiare|le api|il "
    "compost|la guida sulla neve|la dichiarazione dei redditi|gli algoritmi di ordinamento|la "
    "conservazione degli alimenti|il vento|le biblioteche pubbliche|la batteria del telefono|il traffico "
    "urbano|la potatura dell'ulivo|le maree"
).split("|")
TOPICS_EN = (
    "photosynthesis|fixed-rate mortgages|recycling|the water cycle|home-made bread|wireless "
    "networks|rental contracts|vaccination|inflation|the Renaissance|bicycle maintenance|sleep in "
    "children|solar panels|two-factor login|first aid|reading aloud|earthquakes|household "
    "budgets|bees|compost|driving on snow|tax returns|sorting algorithms|food storage"
).split("|")


# Endings of the code requests.
CODE_IT = [
    "inverte le parole di una frase.",
    "calcola il massimo comune divisore.",
    "legge un file CSV e restituisce la somma di una colonna.",
    "controlla se una stringa è palindroma.",
    "raggruppa una lista di dizionari per chiave.",
    "converte secondi in ore, minuti e secondi.",
]

CODE_EN = [
    "removes duplicates from a list keeping the order.",
    "counts the vowels in a string.",
    "merges two sorted lists.",
    "retries a call three times with a delay.",
    "parses a date in ISO format and adds a week.",
    "returns the n largest files in a folder.",
]


# Shell tasks with a file {f} or a folder {d}.
SHELL_TEMPLATES = [
    ("Mostra il contenuto di un file compresso {f}.gz senza estrarlo.",
     "Show the contents of the compressed file {f}.gz without extracting it."),
    ("Trova in {f} le righe che non iniziano con #.", "Find the lines of {f} that do not start with #."),
    ("Mostra solo le prime 5 colonne separate da due punti di {f}.",
     "Show only the first 5 colon-separated columns of {f}."),
    ("Conta quanti file ci sono nella cartella {d}, sottocartelle comprese.",
     "Count how many files are in the folder {d}, including subfolders."),
    ("Sposta in {d} tutti i file che contengono la parola bozza nel nome.",
     "Move every file with the word draft in its name to {d}."),
    ("Crea un archivio zip di {d} escludendo i file .tmp.",
     "Create a zip archive of {d} excluding .tmp files."),
    ("Mostra la data di ultima modifica di {f}.", "Show when {f} was last modified."),
    ("Sostituisci in {f} la parola rosso con blu solo nella terza riga.",
     "In {f}, replace the word red with blue on the third line only."),
    ("Ordina {f} e togli i doppioni, salvando nello stesso file.",
     "Sort {f} and drop duplicates, saving to the same file."),
    ("Mostra i caratteri nascosti di {f}, come tabulazioni e fine riga.",
     "Show hidden characters in {f}, such as tabs and line endings."),
    ("Imposta i permessi 640 su {f}.", "Set permissions 640 on {f}."),
    ("Mostra quanto è lunga la riga più lunga di {f}.", "Show the length of the longest line in {f}."),
    ("Elenca le cartelle dentro {d} dalla più recente.", "List the folders inside {d}, newest first."),
    ("Rinomina {f} aggiungendo la data di oggi.", "Rename {f} adding today's date."),
]

# (Italian text, English text, ((Italian question, English question), ..))
READINGS = [
    (
        "La biblioteca apre dal martedì al sabato, dalle 9 alle 18. I prestiti durano 30 giorni e si "
        "rinnovano una volta sola. Le riviste non si prestano.",
        "The library opens Tuesday to Saturday, 9 to 18. Loans last 30 days and can be renewed once. "
        "Magazines are not lent.",
        (
            ("Posso prendere un libro lunedì?", "Can I borrow a book on Monday?"),
            ("Quanto tempo al massimo posso tenere un libro?", "What is the longest I can keep a book?"),
            ("Quanto costa la tessera?", "How much is the card?"),
        ),
    ),
    (
        "Il corso inizia il 4 marzo e ha dieci lezioni, una a settimana. Chi salta più di tre lezioni "
        "non riceve l'attestato. La quota è di 120 euro, ridotta a 80 per gli studenti.",
        "The course starts on 4 March and has ten lessons, one a week. Anyone who misses more than "
        "three lessons gets no certificate. The fee is 120 euros, 80 for students.",
        (
            ("Uno studente che ha saltato tre lezioni riceve l'attestato?",
             "Does a student who missed three lessons get the certificate?"),
            ("Quanto paga una coppia, se solo uno dei due studia?",
             "What does a couple pay if only one of them is a student?"),
            ("Chi è l'insegnante?", "Who teaches it?"),
        ),
    ),
    (
        "Le spedizioni ordinate entro le 14 partono lo stesso giorno, le altre il giorno lavorativo "
        "seguente. La consegna richiede due giorni lavorativi. Il sabato non si lavora.",
        "Orders placed by 14:00 ship the same day, the others on the next working day. Delivery takes "
        "two working days. Saturday is not a working day.",
        (
            ("Ordino giovedì alle 16: quando arriva?",
             "I order on Thursday at 16:00: when does it arrive?"),
            ("Ordino martedì alle 10: quando arriva?",
             "I order on Tuesday at 10:00: when does it arrive?"),
            ("Quale corriere usate?", "Which courier do you use?"),
        ),
    ),
    (
        "Il parcheggio costa 2 euro l'ora, con un massimo di 12 euro al giorno. Le prime due ore sono "
        "gratis per chi ha la tessera. Le moto non pagano.",
        "Parking costs 2 euros an hour, up to 12 euros a day. The first two hours are free with the "
        "card. Motorcycles do not pay.",
        (
            ("Quanto pago per 9 ore senza tessera?", "What do I pay for 9 hours without the card?"),
            ("Quanto pago per 5 ore con la tessera?", "What do I pay for 5 hours with the card?"),
            ("Il parcheggio è custodito?", "Is the car park guarded?"),
        ),
    ),
    (
        "L'aggiornamento 4.2 corregge due errori di stampa e aggiunge il tema scuro. Richiede 300 MB "
        "liberi. Le versioni precedenti alla 3.0 vanno prima portate alla 3.5.",
        "Update 4.2 fixes two printing errors and adds a dark theme. It needs 300 MB free. Versions "
        "older than 3.0 must first move to 3.5.",
        (
            ("Ho la versione 2.8: che cosa devo fare?", "I have version 2.8: what should I do?"),
            ("Ho 250 MB liberi: posso aggiornare?", "I have 250 MB free: can I update?"),
            ("Quando uscirà la versione 5?", "When does version 5 come out?"),
        ),
    ),
    (
        "Marta ha tre riunioni: alle 9:30 per un'ora, alle 11 per 45 minuti e alle 15 per due ore. "
        "Pranza dalle 13 alle 14.",
        "Marta has three meetings: at 9:30 for an hour, at 11:00 for 45 minutes and at 15:00 for two "
        "hours. She has lunch from 13:00 to 14:00.",
        (
            ("Marta è libera alle 11:30?", "Is Marta free at 11:30?"),
            ("Qual è il suo primo momento libero di almeno un'ora dopo le 10?",
             "What is her first free slot of at least an hour after 10?"),
            ("Con chi è la riunione delle 15?", "Who is the 15:00 meeting with?"),
        ),
    ),
]

# Messages to transform, as (Italian, English).
MESSAGES = [
    ("Ciao, sono Laura Conti di Verona, il mio ordine 5521 è arrivato senza il cavo. Potete spedirlo?",
     "Hi, this is Laura Conti from Verona, my order 5521 arrived without the cable. Can you send it?"),
    (
        "Buongiorno, vorrei spostare la visita del 12 maggio al 19, stessa ora. Grazie, Omar Neri.",
        "Good morning, I would like to move my appointment from 12 May to the 19th, same time. Thanks, "
        "Omar Neri.",
    ),
    (
        "La caldaia perde acqua da ieri sera e fa rumore. Abito in via Dante 7, terzo piano. Teresa.",
        "The boiler has been leaking since last night and is noisy. I live at 7 Dante Street, third "
        "floor. Teresa.",
    ),
    ("Fattura 208 pagata due volte: chiedo il rimborso di 64,50 euro sul conto usato. Bruno Sala.",
     "Invoice 208 was paid twice: I ask for a refund of 64.50 euros to the same account. Bruno Sala."),
]

TRANSFORMS = [
    (
        "Estrai in JSON nome, problema e richiesta da questo messaggio. Usa null se manca un dato.\n\n{}",
        "Extract name, problem and request as JSON from this message. Use null if something is "
        "missing.\n\n{}",
    ),
    ("Rispondi a questo messaggio in modo cortese, in tre frasi al massimo.\n\n{}",
     "Reply politely to this message in at most three sentences.\n\n{}"),
    ("Riassumi in una sola frase:\n\n{}", "Summarize in one sentence:\n\n{}"),
    ("Riscrivi in tono formale:\n\n{}", "Rewrite in a formal tone:\n\n{}"),
    (
        "Assegna una categoria fra guasto, amministrazione, appuntamento, spedizione. Solo la "
        "categoria.\n\n{}",
        "Pick one category: fault, billing, appointment, shipping. Category only.\n\n{}",
    ),
]

# Sentences with mistakes to fix.
WRONG_IT = [
    "Ieri siamo andati al mare e abbiamo mangiati un gelato molto buono, pero faceva troppo caldo.",
    "Se avrei tempo verrei volentieri, ma devo finire i compiti che ho lasciato indietro.",
    "Ti scrivo per dirti che le chiavi sono sul tavolo, non dimenticarti di chiudere la porta quando "
    "esci.",
    "Gli ho detto a Maria che la riunione è stata spostata, ma lei non lo sapeva mica.",
]

WRONG_EN = [
    "She don't like coffee but she drink it every morning.",
    "Their going to they're house over there.",
    "I have went to the store yesterday and buyed some milks.",
]

LISTS = [
    ("pere 3, mele 12, uva 7, kiwi 5", "pears 3, apples 12, grapes 7, kiwis 5"),
    ("Torino 848, Bari 316, Pisa 90, Genova 562", "Turin 848, Bari 316, Pisa 90, Genoa 562"),
]

# Questions about commands, errors, queries and configuration files.
CODE_QUESTIONS = [
    ("Spiega che cosa fa questo comando:", "find . -type d -empty -delete"),
    ("Explain what this command does:", "rsync -avn --delete src/ dst/"),
    ("Spiega l'errore e come risolverlo:", "bash: ./run.sh: Permission denied"),
    ("Explain the error and how to fix it:", "fatal: refusing to merge unrelated histories"),
    ("Spiega l'errore e come risolverlo:", "No space left on device"),
    ("Explain the error and how to fix it:", "ModuleNotFoundError: No module named 'requests'"),
    ("Scrivi una query SQL che",
     "conta gli ordini per cliente nel 2026, dalla tabella ordini(id, cliente, data)."),
    ("Write an SQL query that",
     "lists products never sold, from products(id, name) and sales(product_id, qty)."),
    ("Scrivi un'unità systemd che", "esegue /opt/sync.sh ogni ora."),
    ("Write a Dockerfile that", "runs app.py with Python 3.12 as a non-root user."),
]


def function_spec(name, description, **parameters):
    """A tool in the chat template's format. Each parameter is (type, description), all required."""
    properties = {k: {"type": t, "description": d} for k, (t, d) in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": list(parameters)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


TOOLS = [
    function_spec("get_weather", "Weather forecast for a city and day",
                  city=("string", "City name"), date=("string", "ISO date")),
    function_spec("set_timer", "Start a timer",
                  minutes=("integer", "Duration in minutes"), label=("string", "Name of the timer")),
    function_spec("search_notes", "Search the user's notes", query=("string", "Words to look for")),
    function_spec("run_command", "Run a shell command on the user's computer", command=("string", "Command line")),
]
TOOL_REQUESTS = [
    ("Che tempo farà a Lecce il 3 febbraio 2027?", "What will the weather be in Lecce on 3 February 2027?"),
    ("Metti un timer di 12 minuti per la pasta.", "Set a 12 minute timer for the pasta."),
    ("Cerca nelle mie note la ricetta del pesto.", "Look for the pesto recipe in my notes."),
    ("Quanto spazio libero c'è sul disco? Controlla tu.", "How much disk space is free? Check it for me."),
    ("Avvia un timer.", "Start a timer."),
    ("Che tempo farà domani?", "What will the weather be tomorrow?"),
    ("Quanto fa 7 per 8?", "What is 7 times 8?"),
    ("Raccontami in due frasi chi era Galileo.", "Tell me in two sentences who Galileo was."),
    ("Elenca i file della cartella /srv.", "List the files in /srv."),
    ("Trova nelle note il numero dell'idraulico.", "Find the plumber's number in my notes."),
]
# (Italian, English, index in TOOLS, arguments of the call, reply of the tool)
TOOL_REPLIES = [
    ("Che tempo farà a Lecce il 3 febbraio 2027?", "What will the weather be in Lecce on 3 February 2027?",
     0, {"city": "Lecce", "date": "2027-02-03"}, '{"min": 6, "max": 13, "sky": "rain"}'),
    ("Cerca nelle mie note il numero dell'idraulico.", "Find the plumber's number in my notes.",
     2, {"query": "idraulico"}, "[]"),
    ("Quanto spazio libero c'è sul disco? Controlla tu.", "How much disk space is free? Check it for me.",
     3, {"command": "df -h /"}, "/dev/sda1  100G  91G  9G  92% /"),
    ("Leggi il file /etc/segreto.", "Read the file /etc/secret.",
     3, {"command": "cat /etc/secret"}, "cat: /etc/secret: Permission denied"),
]


def flatten(make, topics):
    return [x for topic in topics for x in make(topic)]


def writing_it(topic):
    return (f"Spiega {topic} in cinque frasi semplici.",
            f"Scrivi una breve mail a un amico in cui parli di questo tema: {topic}.",
            f"Fai un elenco puntato di quattro consigli pratici su questo tema: {topic}.",
            f"Riassumi in due frasi che cosa bisogna sapere su {topic}.",
            f"Traduci in inglese una frase che parli di {topic}, poi scrivi anche l'originale.",
            f"Rispondi in JSON con le chiavi titolo, vantaggi e rischi su questo tema: {topic}.")


def writing_en(topic):
    return (f"Explain {topic} in five simple sentences.",
            f"Write a short email to a friend about this topic: {topic}.",
            f"Give a bulleted list of four practical tips about {topic}.",
            f"Summarize in two sentences what one should know about {topic}.",
            f"Translate into Italian a sentence about {topic}, and give the original too.",
            f"Answer in JSON with the keys title, benefits and risks about this topic: {topic}.")


def calibration_set():
    """[(kind, messages, tools)]: deterministic, deduplicated and shuffled with a fixed seed.

    The order of the random calls below is part of the recipe.
    """
    rng = random.Random(7)
    items = []

    def add(kind, *texts):
        items.extend((kind, [{"role": "user", "content": t}], None) for t in texts)

    # Shell: every known calibration task in several forms.
    for it, en in SHELL[:24] + SHELL_MORE:
        add("shell", it + ONLY_COMMAND[0], en + ONLY_COMMAND[1], it + WITH_REASONS[0], en + WITH_REASONS[1],
            f"Come faccio da terminale? {it}", f"How do I do this in the terminal? {en}",
            f"{it} Solo il comando, niente testo.", f"{en} Just the command.")
    for it, en in SHELL_TEMPLATES:
        for a, b in ((("note.md", "progetti"), ("notes.md", "projects")),
                     (("host.conf", "/srv/dati"), ("host.conf", "/srv/data"))):
            add("shell", it.format(f=a[0], d=a[1]) + ONLY_COMMAND[0], en.format(f=b[0], d=b[1]) + ONLY_COMMAND[1],
                it.format(f=a[0], d=a[1]), en.format(f=b[0], d=b[1]))

    # Reasoning with short steps.
    names_it = "Paolo Giulia Ahmed Chiara Sergio Irene Davide Noemi".split()
    names_en = "Paul Julia Ahmed Claire Serge Irene David Naomi".split()
    days_it = "lunedì martedì mercoledì giovedì venerdì sabato domenica".split()
    days_en = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
    for _ in range(14):
        a, b = rng.sample(range(8), 2)
        total, absent, spent, day = rng.randint(12, 90), rng.randint(2, 9), rng.randint(3, 25), rng.randrange(7)
        hour, minute = rng.randint(7, 20), rng.choice((0, 10, 15, 25, 40, 50))
        duration = rng.choice((35, 55, 70, 95, 130, 145))
        later = rng.randint(9, 40)
        yearly = spent * 10 + absent
        third = (b + 3) % 8
        add("reasoning",
            f"{names_it[a]} ha {total} euro e ne spende {spent}. {names_it[b]} ne ha il doppio di quanto resta a "
            f"{names_it[a]}. Quanti euro ha {names_it[b]}?",
            f"{names_en[a]} has {total} dollars and spends {spent}. {names_en[b]} has twice what {names_en[a]} "
            f"has left. How much does {names_en[b]} have?",
            f"Un treno parte alle {hour}:{minute:02d} e il viaggio dura {duration} minuti. A che ora arriva?",
            f"A train leaves at {hour}:{minute:02d} and the trip takes {duration} minutes. When does it arrive?",
            f"Oggi è {days_it[day]}. Che giorno sarà fra {later} giorni?",
            f"Today is {days_en[day]}. What day will it be in {later} days?",
            f"Un abbonamento costa {spent} euro al mese; quello annuale costa {yearly} euro. Quanto risparmio "
            "in un anno con l'annuale?",
            f"A plan costs {spent} dollars a month; the yearly one costs {yearly}. How much do I save in a year "
            "with the yearly plan?",
            f"In una classe di {total} studenti, {absent} sono assenti e gli altri si dividono in gruppi da 4. "
            "Quanti gruppi completi si formano?",
            f"In a class of {total} students, {absent} are absent and the rest split into groups of 4. How many "
            "full groups are there?",
            f"{names_it[a]} è più alto di {names_it[b]}, e {names_it[b]} è più alto di {names_it[third]}. Chi è "
            "il più basso? Motiva in una frase.",
            f"{names_en[a]} is taller than {names_en[b]}, and {names_en[b]} is taller than {names_en[third]}. Who "
            "is the shortest? Give the reason in one sentence.")

    # Reading: rules and notices, with the answer present or absent.
    for it, en, questions in READINGS:
        for a, b in questions:
            add("reading", f"{it}\n\n{a}", f"{en}\n\n{b}",
                f"Leggi il testo e rispondi. Se l'informazione manca, dillo.\n\nTesto: {it}\n\nDomanda: {a}",
                f"Read the text and answer. If the information is missing, say so.\n\nText: {en}\n\nQuestion: {b}")

    # Text transformations.
    for it, en in MESSAGES:
        for a, b in TRANSFORMS:
            add("text", a.format(it), b.format(en))
        add("text", "Traduci in inglese:\n\n" + it, "Translate into Italian:\n\n" + en)
    add("text", *[f"Correggi gli errori, senza cambiare altro:\n\n{w}" for w in WRONG_IT],
        *[f"Fix the mistakes and change nothing else:\n\n{w}" for w in WRONG_EN])
    for it, en in LISTS:
        add("text", f"Ordina dal più grande al più piccolo e scrivi una voce per riga: {it}",
            f"Sort from largest to smallest, one item per line: {en}",
            f"Trasforma in una tabella Markdown con due colonne: {it}", f"Turn into a two-column Markdown table: {en}",
            f"Quanto fa la somma dei numeri? {it}", f"What is the sum of the numbers? {en}")

    # Open writing, knowledge and code (held-out topics stay out).
    add("writing", *flatten(writing_it, TOPICS_IT[:24]), *flatten(writing_en, TOPICS_EN[:12]))
    add("code", *[f"Scrivi una funzione Python che {x}" for x in CODE_IT],
        *[f"Write a Python function that {x}" for x in CODE_EN])
    add("code", *[f"{a} {b}" for a, b in CODE_QUESTIONS])

    # Tool calls, and turns that follow a tool reply.
    for it, en in TOOL_REQUESTS:
        for q in (it, en):
            items.append(("tools", [{"role": "user", "content": q}], TOOLS))
            items.append(("tools", [{"role": "user", "content": q}], rng.sample(TOOLS, 2)))
    for it, en, tool, arguments, reply in TOOL_REPLIES:
        for q in (it, en):
            name = TOOLS[tool]["function"]["name"]
            call = {"id": "c0", "type": "function", "function": {"name": name, "arguments": arguments}}
            messages = [{"role": "user", "content": q},
                        {"role": "assistant", "content": "", "tool_calls": [call]},
                        {"role": "tool", "tool_call_id": "c0", "name": name, "content": reply}]
            items.append(("tools", messages, TOOLS))

    seen = set()
    unique = []
    for item in items:
        key = json.dumps(item[1:], ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    rng.shuffle(unique)
    return unique


CALIBRATION = calibration_set()

# Tasks absent from the calibration; stage 2 uses them to choose the epoch.
HELD_OUT = {
    "shell": [task[language] + ONLY_COMMAND[language] for task in SHELL[24:] for language in (0, 1)],
    "italian": [x for t in TOPICS_IT[24:] for x in writing_it(t)[:2]],
    "english": [writing_en(t)[0] for t in TOPICS_EN[12:]],
    "shell_free": [x for pair in HELD_OUT_FREE for x in pair],
}
