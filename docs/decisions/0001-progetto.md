# 0001 — Come è fatto il progetto

Data: 2026-12-11.

Prima vengono i casi d'uso, poi il motore. Tutti i casi d'uso girano
prevalentemente sulla NPU. Sulla NPU sta un modello alla volta: un
servizio lo tiene residente, lo cambia su richiesta e ripiega sulla CPU
se la NPU manca o fallisce.

Conseguenze:

- Il servizio è un repository separato dal motore, per non estendere la
  licenza del motore ai programmi che lo usano.
- Questo repository tiene lo stato e le misure; i componenti sono
  agganciati per commit in `components.yaml`.
