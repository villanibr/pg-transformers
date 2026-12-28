"""How the size of the pieces from pgt_chunks changes what a search finds.

Ten contracts of 90 ordinary sentences, each with one unusual sentence in its
last third, and one search for each. Prints how often the right contract comes
first, for the whole text (which pgt_embed cuts) and for pieces of each size.
Small and synthetic: enough to compare sizes, not to rate a model.

  python bench/chunk_sizes.py all-minilm-int8 64 128 256     # needs the loaded model, $PGT_DSN
"""
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psycopg

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pg_transformers import registry

SESSIONS = 4   # each one holds a copy of the model and uses one core

FILL = {"en": ["The supplier shall deliver the goods to the warehouse within ten business days.",
    "Payment is due thirty days after receipt of the invoice.",
    "All notices must be sent in writing to the addresses listed on the first page.",
    "The buyer shall inspect the goods on arrival and report visible defects.",
    "This agreement is governed by the laws of the State of New York.",
    "The parties shall keep accurate records of every shipment.",
    "Prices do not include sales tax, which the buyer will pay separately.",
    "The supplier warrants that the products conform to the specifications in Annex A.",
    "Insurance during transport is the responsibility of the supplier.",
    "Amendments are valid only when signed by both parties.",
    "The buyer shall provide a safe place for unloading.",
    "Packaging must comply with the applicable environmental rules.",
    "If any clause is held invalid, the remaining clauses stay in force.",
    "The supplier may subcontract transport to a licensed carrier.",
    "Each party appoints a representative for daily matters."],
    "pt": ["O fornecedor entregará os produtos no depósito em até dez dias úteis.",
    "O pagamento vence trinta dias após o recebimento da nota fiscal.",
    "As notificações serão feitas por escrito nos endereços da primeira página.",
    "O comprador examinará os produtos na chegada e informará defeitos visíveis.",
    "Este contrato é regido pelas leis da República Federativa do Brasil.",
    "As partes manterão registros exatos de cada remessa.",
    "Os preços não incluem tributos, que o comprador pagará à parte.",
    "O fornecedor garante que os produtos atendem às especificações do Anexo A.",
    "O seguro durante o transporte é responsabilidade do fornecedor.",
    "Alterações só valem quando assinadas por ambas as partes.",
    "O comprador oferecerá local seguro para o descarregamento.",
    "As embalagens devem cumprir as normas ambientais aplicáveis.",
    "Se uma cláusula for considerada inválida, as demais continuam em vigor.",
    "O fornecedor pode subcontratar o transporte com empresa habilitada.",
    "Cada parte nomeia um representante para assuntos do dia a dia."]}
NEEDLE = {"en": [("Either side may end the contract early by giving sixty days of notice.",
    "early termination"),
    ("The parties will not disclose trade secrets learned during the project.",
    "confidential information"),
    ("Disputes shall be settled by a panel of three arbitrators in Geneva.",
    "arbitration of conflicts"),
    ("The software license covers up to fifty named users.",
    "how many people can use the program"),
    ("The tenant must return the keys and repaint the walls when leaving.",
    "obligations when moving out of the apartment"),
    ("Employees receive four weeks of paid vacation per year.",
    "annual leave for staff"),
    ("Late deliveries are penalized with two percent of the price per week.",
    "fine for delay"),
    ("The insured must report a car accident within five days.",
    "deadline to notify a vehicle crash"),
    ("The doctor explained the risks of the surgery to the patient.",
    "informed consent before an operation"),
    ("Personal data is deleted two years after the account is closed.",
    "how long customer information is kept")],
    "pt": [("Qualquer das partes pode encerrar o contrato antes do prazo com aviso de sessenta dias.",
    "rescisão antecipada"),
    ("As partes não revelarão segredos comerciais conhecidos durante o projeto.",
    "informações confidenciais"),
    ("As controvérsias serão resolvidas por três árbitros em São Paulo.",
    "cláusula de arbitragem"),
    ("A licença do software cobre até cinquenta usuários nomeados.",
    "quantas pessoas podem usar o programa"),
    ("O inquilino deve devolver as chaves e pintar as paredes ao sair.",
    "obrigações ao desocupar o imóvel"),
    ("Os empregados têm trinta dias de descanso remunerado por ano.",
    "férias anuais"),
    ("Entregas atrasadas geram desconto de dois por cento do preço por semana.",
    "multa por atraso"),
    ("O segurado deve comunicar o acidente de carro em até cinco dias.",
    "prazo para avisar sobre batida de veículo"),
    ("O médico explicou ao paciente os riscos da cirurgia.",
    "consentimento antes da operação"),
    ("Os dados pessoais são apagados dois anos após o fim da conta.",
    "por quanto tempo as informações do cliente são guardadas")]}


def main(key, sizes):
    lang = "en" if registry.model(key)["languages"] == "English" else "pt"
    passage, query = ("passage: ", "query: ") if "e5" in key else ("", "")
    rng, docs = random.Random(7), []
    for needle, _ in NEEDLE[lang]:
        s = [rng.choice(FILL[lang]) for _ in range(90)]
        s.insert(rng.randint(60, 85), needle)
        docs.append("\n\n".join(" ".join(s[i:i + 6]) for i in range(0, len(s), 6)))

    conns = [psycopg.connect(registry.default_dsn(), autocommit=True) for _ in range(SESSIONS)]

    def embed(texts):
        def part(n):
            return [conns[n].execute("select pgt_embed(%s, %s)", (key, t)).fetchone()[0] for t in texts[n::SESSIONS]]
        out = [None] * len(texts)
        with ThreadPoolExecutor(SESSIONS) as pool:
            for n, vecs in enumerate(pool.map(part, range(SESSIONS))):
                out[n::SESSIONS] = vecs
        return np.array(out)

    queries = embed([query + q for _, q in NEEDLE[lang]])
    for size in [None] + sizes:
        texts, owner = [], []
        for d, doc in enumerate(docs):
            pieces = [doc] if size is None else [r[0] for r in conns[0].execute(
                "select chunk from pgt_chunks(%s, %s, max_tokens => %s, prefix => %s)", (key, doc, size, passage))]
            texts += [passage + p for p in pieces]
            owner += [d] * len(pieces)
        sims, owner = queries @ embed(texts).T, np.array(owner)
        best = np.array([[row[owner == d].max() for d in range(len(docs))] for row in sims])
        ranks = 1 + (best > np.diag(best)[:, None]).sum(axis=1)
        print(f"{key} {size or 'whole text'}: right contract first {(ranks == 1).sum()} of {len(docs)}, "
              f"mean rank {ranks.mean():.1f}, {len(texts)} vectors", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(x) for x in sys.argv[2:]])
