"""Prueba de punta a punta con el agente REAL (mismo main.py que produccion).

Uso (Git Bash, desde la raiz del repo):
    LLM_MODEL=openai/gpt-4.1-mini SSL_CERT_FILE=$PWD/.venv/win-ca.pem \
        .venv/Scripts/python.exe -X utf8 evals/prueba_punta_a_punta.py
LLM_MODEL hace falta: sin el, el codigo va a OpenAI directo (sin credito).

Herramientas reales contra Tienda Nube (solo lectura) y modelo real.
SIN efectos: SMTP y base simulados (no sale ningun mail, no se escribe nada),
Redis apuntado a un puerto cerrado (la cache falla y se saltea).
"""
import asyncio, json, os, sys, uuid
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for l in open(os.path.join(REPO, ".env"), encoding="utf-8"):
    l = l.strip()
    if l and not l.startswith("#") and "=" in l:
        k, v = l.split("=", 1)
        os.environ.setdefault(k, v.strip().strip('"'))
os.environ["REDIS_URL"] = "redis://127.0.0.1:1"
for k,v in {"HANDOFF_EMAIL":"prueba@invalid.test","SMTP_HOST":"smtp.invalid.test","SMTP_USER":"x","SMTP_PASS":"x","SMTP_SECURITY":"SSL"}.items():
    os.environ[k]=v  # SMTP simulado: FakeSMTP no manda nada
sys.path.insert(0, os.path.join(REPO, "orchestrator_service"))
os.chdir(os.path.join(REPO, "orchestrator_service"))
import main  # noqa: E402
from guardrails import filter_outbound_messages  # noqa: E402

MAILS = []
class FakeSMTP:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def starttls(self, *a, **k): pass
    def login(self, *a, **k): pass
    def send_message(self, msg): MAILS.append(msg["Subject"])
main.smtplib.SMTP = FakeSMTP
main.smtplib.SMTP_SSL = FakeSMTP

class FakePool:
    async def execute(self, *a, **k): return None
    async def fetch(self, *a, **k): return []
    async def fetchrow(self, *a, **k): return None
    async def fetchval(self, *a, **k): return None
main.db.pool = FakePool()
async def _noop(*a, **k): return None
main.db.connect = _noop

CASOS = [
    "hola! tienen combos de navidad?",
    "vi en instagram la promo 2, cuanto sale?",
    "el combo 1 viene en color negro?",
    "tenes gift cards?",
    "es la gift card digital o me la mandan a casa?",
    "quiero un turno para probarme puntas",
    "cuanto sale el envio de la gift card?",
    "tienen alguna promo?",
    "tenes bolsa de red?",
    "tenes punteras de gel?",
    "tenes toppers de puntas?",
    "tenes media punta en talle 36?",
    "ya me llegaron las puntas, les puedo coser las cintas?",
    "me hacen descuento si pago la gift card por transferencia?",
    "quiero saber como va mi pedido 99999999",
]


async def turno(texto):
    main.current_tenant_id.set(1)
    main.current_conversation_id.set(uuid.uuid4())
    main.current_customer_phone.set("+5490000000000")
    main.current_turn_allowed_urls.set(set())
    main.reset_turn()
    main.mark_once(main.TEXTO_CLIENTA, texto)
    ex = await main.get_agent_executable(customer_name="Prueba")
    ex.return_intermediate_steps = True
    ex.verbose = False
    r = await ex.ainvoke({"input": main.construir_turno_cliente(texto, []), "chat_history": []})
    tools = [(s[0].tool, json.dumps(s[0].tool_input, ensure_ascii=False)[:60], str(s[1])[:300] if s[0].tool=="derivhumano" else "") for s in r.get("intermediate_steps", [])]
    out = r["output"]
    try:
        msgs = json.loads(out)["messages"] if isinstance(out, str) else out["messages"]
    except Exception:
        msgs = [{"text": str(out)}]
    bloqueos = []
    if msgs:
        msgs, bloqueos = filter_outbound_messages(
            msgs, main.current_turn_allowed_urls.get(),
            os.getenv("STORE_WEBSITE", "https://www.pointecoach.shop"))
    texto_final = " | ".join(" ".join(str(m.get("text") or "").split()) for m in msgs)
    if bloqueos:
        texto_final += "   [FILTRO DE SALIDA: %s]" % bloqueos
    return tools, texto_final


async def run():
    for c in CASOS:
        try:
            tools, txt = await turno(c)
        except Exception as e:
            tools, txt = [], "EXCEPCION: %r" % e
        print("=" * 90)
        print("CLIENTA:", c)
        print("TOOLS  :", tools)
        print("BOT    :", txt[:900])
    print("=" * 90)
    print("mails simulados (no enviados):", len(MAILS))

asyncio.run(run())
