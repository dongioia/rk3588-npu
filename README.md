# rk3588-npu

Qui tengo il lavoro per far girare un modello linguistico sulla NPU del
RK3588 con un kernel mainline e il driver `rocket`, cioè senza il kernel
del produttore. Provo su una Rock 5B+.

Il codice sta altrove. Kernel, motore, modello e Mesa hanno ciascuno il
proprio repository, o lo avranno. Questo serve a tenerli insieme: dice a
che punto sono, quali commit vanno usati l'uno con l'altro, e raccoglie
le misure. Le guide d'installazione arriveranno qui.

## A che punto è

Non è pronto per l'uso quotidiano. Oggi il modello gira, ma a mano.

| Pezzo | Stato |
|---|---|
| Kernel | Un ramo di 17 commit sopra la base 7.4. Non l'ho ancora pubblicato e manca una guida. |
| Motore | Prefill e decode vanno sulla NPU. Deriva dal lavoro di happyme531 (AGPL-3.0) e non è ancora un repository a sé. |
| Modello | Un Qwen 4B quantizzato W4A8, pubblico, Apache-2.0. |
| Servizio | Non c'è. Per ora un lanciatore ricarica il modello a ogni richiesta. |
| Mesa | `rocket` con teflon per le reti convoluzionali int8. È un filone separato: l'LLM non passa da lì. |

I repository e i commit esatti sono in `components.yaml`. Dove un campo
dice «da verificare» è perché non l'ho ancora controllato, non perché
sia un dettaglio.

## Dove guardare

- `STATUS.md`: che cosa è fatto e che cosa viene dopo.
- `components.yaml`: componenti, commit e licenze.
- `docs/decisions/`: le scelte di fondo, una per file.
- `results/`, `docs/guide/` e `packaging/`: vuote per ora. Ci andranno
  misure, guide d'installazione e pacchetti.

## Licenze

Quello che sta in questo repository è sotto licenza MIT (`LICENSE`).

I componenti no: ognuno tiene la sua, e sono diverse fra loro. GPL-2.0
il kernel, AGPL-3.0 il motore, Apache-2.0 il modello, MIT Mesa. Prima
di riusare qualcosa conviene guardare `components.yaml`.
