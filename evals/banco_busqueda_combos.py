"""Banco de busqueda con combos: corre las TOOLS REALES del bot, sin modelo.

Pregunta que responde: si los combos se publican, ¿la clienta que busca un
producto suelto lo sigue encontrando? ¿Y la que pide una promo ve los combos?

Por que existe: medido el 2026-12-16, con los combos publicados "bolsa de red"
devolvia SOLO combos y la Bolsa de Malla desaparecia (el rescate solo corre con
la busqueda vacia). El arreglo (_apartar_combos) se probo primero con una
simulacion que reimplementaba la logica; esto corre el codigo de verdad:
search_specific_products, el rescate por categoria, la busqueda ampliada y la
cache, contra la API real de Tienda Nube.

- Los combos se marcan publicados y con stock SOLO EN MEMORIA (se envuelve
  is_product_available). La tienda no se toca: todo es lectura.
- Redis se reemplaza por un dict, para probar que la cache NO cruza resultados
  entre una clienta que hablo de "promo" y otra que no.

Uso:
    python evals/banco_busqueda_combos.py
"""
import asyncio
import io
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "orchestrator_service"))

ENV = {}
for _l in io.open(RAIZ / ".env", encoding="utf-8", errors="ignore"):
    _l = _l.strip()
    if _l and not _l.startswith("#") and "=" in _l:
        _k, _, _v = _l.partition("=")
        ENV[_k.strip()] = _v.strip().strip('"').strip("'")
for clave in ("TIENDANUBE_STORE_ID", "TIENDANUBE_ACCESS_TOKEN"):
    os.environ[clave] = ENV[clave]
os.environ.setdefault("OPENAI_API_KEY", "x")
# En una red que intercepta TLS, httpx no reconoce el certificado de la API. Si
# existe el paquete de certificados de Windows exportado al venv, se usa ese
# (solo para este script local; produccion no lo necesita).
_CA = RAIZ / ".venv" / "win-ca.pem"
if _CA.exists():
    os.environ.setdefault("SSL_CERT_FILE", str(_CA))
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")

import main  # noqa: E402

COMBOS_CAT = "Combos"


class RedisDeMentira:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def setex(self, k, ttl, v):
        self.d[k] = v

    def set(self, k, v, *a, **kw):
        self.d[k] = v

    def delete(self, *ks):
        for k in ks:
            self.d.pop(k, None)


def publicar_combos_en_memoria(cid):
    real = main.is_product_available

    def disponible(p):
        if isinstance(p, dict) and any(c.get("id") == cid for c in (p.get("categories") or [])
                                       if isinstance(c, dict)):
            p = dict(p, published=True,
                     variants=[dict(v, stock=5) for v in (p.get("variants") or [])])
        return real(p)
    main.is_product_available = disponible


def nombres(res):
    if isinstance(res, dict):
        res = res.get("productos") or []
    if not isinstance(res, list):
        return [str(res)[:60]]
    return [p.get("name", "?") for p in res if isinstance(p, dict)]


async def buscar(texto_clienta, q):
    main.reset_turn()
    main.mark_once(main.TEXTO_CLIENTA, texto_clienta)
    return await main.search_specific_products.coroutine(q=q)


async def correr():
    main.redis_client = RedisDeMentira()
    cid = await main._categoria_combos()
    if not cid:
        sys.exit("La tienda no tiene categoria Combos: no hay nada que probar.")
    publicar_combos_en_memoria(cid)
    print("categoria Combos:", cid, "(combos publicados SOLO en memoria)")
    print()

    casos = [
        # (texto de la clienta, q que manda el modelo, que tiene que aparecer, que NO, primero)
        ("tenes bolsa de red?", "Bolsa de red", "Bolsa de Malla", "Combo", None),
        ("tenes punteras de gel?", "Punteras de gel", "Punteras", "Combo", None),
        ("tenes media punta de lona?", "Media punta de lona", "edia punta", "Combo", None),
        ("tenes media punta?", "Media punta", "edia punta", "Combo", None),
        ("vi en instagram la promo de media punta + medias convertibles",
         "Media punta", "Combo Navidad 1", None, "Combo"),
        ("quiero la promo 2 de navidad", "Promo 2", "Combo Navidad 2", None, "Combo"),
        ("cuanto sale la promo de los 4 productos?", "Combo", "Combo Navidad 4", None, "Combo"),
    ]
    problemas = 0
    for texto, q, debe, no_debe, primero in casos:
        res = nombres(await buscar(texto, q))
        unido = " | ".join(res)
        fallas = []
        if debe and debe.lower() not in unido.lower():
            fallas.append("falta '%s'" % debe)
        if no_debe and any(n.lower().startswith(no_debe.lower()) for n in res):
            fallas.append("aparece '%s'" % no_debe)
        if primero and (not res or not res[0].lower().startswith(primero.lower())):
            fallas.append("no empieza por '%s'" % primero)
        problemas += bool(fallas)
        print("[%s] clienta: %-58s q=%r" % ("OK " if not fallas else "MAL", texto[:58], q))
        print("      %s" % (unido[:200] or "(vacio)"))
        if fallas:
            print("      -> " + "; ".join(fallas))

    # La cache es global: misma q, dos clientas distintas.
    print()
    print("cache: misma busqueda 'Media punta', primero una que dijo 'promo' y despues una que no")
    main.redis_client.d.clear()   # cache vacia: la primera escribe, la segunda lee
    a = nombres(await buscar("vi la promo de media punta + medias", "Media punta"))
    print("  la primera (dijo promo) recibio primero: %s" % (a[0] if a else "(vacio)"))
    b = nombres(await buscar("tenes media punta talle 36?", "Media punta"))
    cruza = bool(b) and b[0].lower().startswith("combo")
    problemas += cruza
    print("  [%s] la segunda %s" % ("MAL" if cruza else "OK ", "recibio combos primero (CACHE CRUZADA)" if cruza
                                    else "recibio los productos sueltos: %s" % (b[0] if b else "(vacio)")))
    print()
    print("problemas: %d" % problemas)
    return 1 if problemas else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(correr()))
