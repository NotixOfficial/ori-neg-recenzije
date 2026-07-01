# Klasičan vs LLM - metrike

Provider=groq, model=llama-3.3-70b-versatile. Pokušano max 120 primera. LLM metrike su SAMO na validnim odgovorima (api_error redovi isključeni); `@n=` označava broj evaluiranih primera. Klasičan model je poravnat na isti skup kao najbolji prompt (n=120) radi poštenog McNemar poređenja.

| sistem                     |   f1_macro |   f1_neg |   recall_neg |   precision_neg |   accuracy |
|:---------------------------|-----------:|---------:|-------------:|----------------:|-----------:|
| klasičan (svm_char) @n=120 |     0.6994 |   0.5867 |       0.5946 |          0.5789 |     0.7417 |
| LLM/basic @n=120           |     0.7964 |   0.72   |       0.7297 |          0.7105 |     0.825  |

## Statistički testovi (klasičan vs LLM/basic)

- **McNemar**: statistic=2.531, p=0.1116, značajno(0.05)=False (tabela [[n11,n10],[n01,n00]]=[[78, 11], [21, 10]])
- **Cohen's kappa** (saglasnost): 0.3838
- Najbolji prompt po f1_macro: **basic**
- API greške (isključene iz metrika): {'basic': 0, 'defined': 110, 'oneshot': 108}
- Izostavljeni promptovi (<30 validnih, free-tier rate-limit): defined (validnih=10/120), oneshot (validnih=12/120)

> Napomena: Groq **free-tier dnevni/min token limit** je iscrpljen, pa su duži promptovi (`defined`, `oneshot`) odbijeni u najvećem delu (validnih <30, izostavljeni iz tabele). **`basic` prompt je prošao u celosti (n=120, 0 grešaka) i nosi glavni zaključak.** Sam fakt da duži promptovi udaraju na limit je praktičan nalaz o propusnosti/ceni LLM API-ja (predlog sekcija 5.2; vidi cost_latency). Za kompletan 3-prompt eksperiment potreban je plaćeni tier ili više dana.
