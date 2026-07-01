# Vreme inferencije i cena

| sistem | sek/recenzija | cena / 1000 inferencija |
|---|---|---|
| klasičan (CPU, lokalno) | ~0.001 | ~$0.00 |
| LLM/basic | 0.0000 | zavisi od Groq cenovnika (~$0.4-0.8/M tok.) |
| LLM/defined | 37.3363 | zavisi od Groq cenovnika (~$0.4-0.8/M tok.) |
| LLM/oneshot | 38.6857 | zavisi od Groq cenovnika (~$0.4-0.8/M tok.) |

Klasičan model: trening svih modela < 5 min na CPU, inferencija ~1 ms/rec, bez troška po pozivu. LLM: zavisi od API limita i cene.

> Napomena: LLM latencija NIJE čisto izmerena: `basic` timing je cache-hit (resume), a `defined/oneshot` su naduvani backoff-om zbog rate-limita. Iz pojedinačnog poziva latencija je ~0.16 s/rec; čist $/1000 zahteva neograničen (plaćeni) run. Tabela je indikativna, ne merodavna.
