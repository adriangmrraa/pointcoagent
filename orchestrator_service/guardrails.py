"""Filtro determinístico de salida (guardrail pre-envío).

Regla de negocio (2026-07): el bot solo puede enviar links e imágenes que las
tools devolvieron EN ESTE MISMO TURNO (más la home de la tienda). Una burbuja
con un link no verificado se descarta entera: si el link no salió de una tool
de este turno, la ficha de producto que lo acompaña tampoco es confiable.

Esto NO depende del prompt: es la garantía de última línea contra respuestas
con productos reciclados de turnos anteriores o inventados (caso real del
2026-01: consulta por medias respondida con zapatillas de punta de $210.000
que la tool nunca devolvió en ese turno).

Funciones puras, sin dependencias: testeables con tests/test_guardrails.py.
"""
import json
import re

_URL_RE = re.compile(r'https?://[^\s\)\]\}"\'<>]+', re.IGNORECASE)
_PRICE_NONE_RE = re.compile(r'(?i)precio:\s*\$?\s*(none|null)\b')

FALLBACK_TEXT = (
    "Uy, me mareé con ese último detalle y prefiero no pasarte info que no sea exacta. "
    "Contame de nuevo qué estás buscando y te muestro las opciones reales que tenemos!"
)


def normalize_url(url) -> str:
    """Normaliza para comparar: sin esquema, sin www, sin query/fragment, sin barra final."""
    if not url:
        return ""
    u = str(url).strip().lower()
    u = re.sub(r"^https?://", "", u)
    if u.startswith("www."):
        u = u[4:]
    u = u.split("?")[0].split("#")[0]
    return u.rstrip("/").rstrip(".,;:!")


def extract_urls(text) -> list:
    if not text:
        return []
    return [m.rstrip(".,;:!?") for m in _URL_RE.findall(str(text))]


def collect_urls(obj) -> set:
    """Toda URL presente en el resultado de una tool (estructura arbitraria)."""
    if obj is None:
        return set()
    if isinstance(obj, str):
        raw = obj
    else:
        try:
            raw = json.dumps(obj, ensure_ascii=False, default=str)
        except Exception:
            raw = str(obj)
    return set(extract_urls(raw))


def filter_outbound_messages(messages, allowed_urls, store_website=""):
    """Filtra la respuesta final antes de enviarla.

    messages: lista de dicts {text, imageUrl, ...}.
    Devuelve (mensajes_permitidos, motivos_de_bloqueo).

    - imageUrl no verificada -> se quita la imagen (la burbuja de texto sigue).
    - link no verificado en el texto -> se descarta la burbuja completa.
    - "Precio: $None"/null -> se reemplaza por "Precio: a consultar".
    """
    allowed = {normalize_url(u) for u in (allowed_urls or set()) if u}
    if store_website:
        allowed.add(normalize_url(store_website))
    allowed.discard("")

    kept, blocked = [], []
    for m in messages:
        msg = dict(m)
        text = msg.get("text") or ""
        image = msg.get("imageUrl")

        if image and normalize_url(image) not in allowed:
            blocked.append(f"imagen no verificada: {image}")
            msg["imageUrl"] = None

        bad = [u for u in extract_urls(text) if normalize_url(u) not in allowed]
        if bad:
            blocked.append(f"burbuja descartada por link no verificado: {bad[0]}")
            continue

        if text:
            msg["text"] = _PRICE_NONE_RE.sub("Precio: a consultar", text)
            # Ultima barrera: ningun codigo de gift card sale por WhatsApp, venga
            # de donde venga (una tool, el historial, un descuido del modelo). Un
            # codigo es plata de una clienta. Va DESPUES del chequeo de links: un
            # link con un codigo adentro ya fue validado o descartado arriba.
            msg["text"] = mask_private_codes(msg["text"])

        if msg.get("text") or msg.get("imageUrl"):
            kept.append(msg)

    return kept, blocked


# --- FUGA DE INTERNALS (2026-08) -------------------------------------------
# Caso real: una clienta preguntó por puntas para su hija y recibió por WhatsApp
# el JSON crudo {"tool_uses":[{"recipient_name":"functions.derivhumano",...}]}.
# El modelo, forzado a responder JSON (response_format=json_object), a veces
# ESCRIBE la invocación de la tool como texto en vez de emitirla como tool_call.
# Ese JSON caía en el "last resort: stringify" del parser y salía tal cual.
# Estas funciones lo detectan para que nunca llegue al cliente.

_LEAK_KEYS = {
    "tool_uses",
    "tool_calls",
    "multi_tool_use",
    "recipient_name",
    "function_call",
    "functions",
    "tool_name",
    "action_input",
    "agent_scratchpad",
}

_LEAK_TEXT_RE = re.compile(
    r'("(tool_uses|tool_calls|recipient_name|function_call|action_input)"\s*:)'
    r'|(functions\.[a-z_]\w*)'
    r'|(multi_tool_use\.parallel)',
    re.IGNORECASE,
)

TOOL_LEAK_FALLBACK_TEXT = (
    "Uy, se me trabó el sistema justo con tu mensaje y no quiero contestarte cualquier cosa. "
    "Me lo repetís y lo vemos?"
)

TOOL_LEAK_RETRY_HINT = (
    "SISTEMA: tu último output fue una invocación de herramienta ESCRITA COMO TEXTO. "
    "Eso es un error: si necesitás una herramienta, invocala de verdad (tool call). "
    'El contenido que devolvés SIEMPRE tiene que ser el JSON {"messages": [...]} '
    "dirigido a la clienta, nunca la llamada a la herramienta. "
    "Si en este turno YA ejecutaste una herramienta de verdad, NO la repitas: "
    "escribí directamente el mensaje para la clienta con los datos que ya tenés."
)


def _walk_keys(obj, depth=0):
    """Todas las claves de un objeto anidado (profundidad acotada)."""
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_keys(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj[:50]:
            yield from _walk_keys(item, depth + 1)


def detect_internal_leak(output):
    """Devuelve el motivo si `output` es una llamada a tool y no una respuesta.

    Acepta el output crudo del agente: str, dict o lista. None = está limpio.
    """
    if output is None:
        return None

    # 1. Estructura: claves propias del protocolo de tools.
    if isinstance(output, (dict, list)):
        for key in _walk_keys(output):
            if key.lower() in _LEAK_KEYS:
                return f"clave interna en el output: {key}"
        try:
            raw = json.dumps(output, ensure_ascii=False, default=str)
        except Exception:
            raw = str(output)
    else:
        raw = str(output)

    # 2. Texto: el JSON pudo no parsear (truncado) y seguir siendo una tool call.
    match = _LEAK_TEXT_RE.search(raw)
    if match:
        return f"patrón de invocación de tool en el texto: {match.group(0)[:60]}"

    return None


# --- CONSEJOS DE CALCE INVENTADOS (2026-11) ---------------------------------
# El bot no sabe como le va a calzar una zapatilla a una clienta: depende del
# pie. Cuando opina igual -"las hormas son chicas, pedi un numero mas que el de
# calle"- la clienta compra el talle equivocado y termina en un cambio o en un
# viaje al local al vacio. Para puntas ademas contradice todo el protocolo de
# fitting, que existe justamente porque hay que tomarle el pie.
#
# La prohibicion esta en el prompt, y ademas se chequea aca en codigo. Lo que
# se midio con el modelo real y descripciones IGUALES a las de produccion
# (cortadas en 300 caracteres): ante un talle que no existe inventaba
# conversiones -"el 38 equivale a 5 1/2"- en 2 de 4 corridas; con el prompt y el
# guardia, en 0. Una primera medicion decia "8 de 8" y estaba mal: el arnes le
# pasaba la descripcion completa y el modelo copiaba la orientacion de talle que
# escribe la propia tienda (ver AGENTS.md, Consejos de Calce).
#
# IMPORTANTE: esto detecta AFIRMACIONES sobre el calce. Preguntarle el talle a
# la clienta, o decirle que talles hay, es correcto y no tiene que disparar.
_CALCE_RE = re.compile(
    r"(?i)("
    r"horma[s]?\s+(es|son|suele|suelen|viene[n]?|queda|quedan)\s*\w*\s*(chic|grand|angost|anch|peque)"
    r"|(ped[ií]|eleg[ií]|llev[aá]|tom[aá]|compr[aá]|conviene|recomiend\w*|sugier\w*|recomendable)"
    r"[^.?!]{0,45}?(un|medio)\s+(n[uú]mero|talle)\s+(m[aá]s|menos)"
    r"|un\s+(n[uú]mero|talle)\s+(m[aá]s|menos)\s+(del?|que|de)\s+(tu|el|su)?\s*(calle|calzado|talle|n[uú]mero)"
    # "equivale a 5 1/2" es una conversion de talles igual que "equivale al
    # talle 5": el numero puede venir sin la palabra. Caso real medido: "En
    # talle 38 (equivale a 5 1/2 o 6 segun numeracion)".
    r"|equivale[n]?\s+a[l]?\s+(un\s+|el\s+)?(talle|n[uú]mero|\d)"
    r"|(ser[ií]a|seria[n]?|son)\s+(un|el|los)?\s*(talle|n[uú]mero)s?\s*\d"
    r"|te\s+(va|van)\s+a\s+(quedar|calzar)"
    r"|te\s+(quedar[ií]a|calzar[ií]a)"
    r"|suele[n]?\s+calzar"
    r"|calza[n]?\s+(m[aá]s\s+)?(chico|grande|justo|holgado)"
    r")"
)

FIT_RETRY_HINT = (
    "SISTEMA: tu último output opina sobre el CALCE o la HORMA, o convierte un "
    "talle de calle en un talle de danza. Eso está prohibido: no sabés cómo le "
    "va a quedar, depende del pie de cada una, y si se equivoca termina en un "
    "cambio o en un viaje al local al vacío. "
    "Reescribí el mensaje: decí SOLO qué talles existen según el campo "
    "`variants` de la tool, sin ninguna equivalencia ni recomendación de "
    "número, y ofrecele que una asesora le tome el pie (fitting) si necesita "
    "que la orienten. El resto del mensaje (productos, precios, links) dejalo igual."
)

FIT_FALLBACK_TEXT = (
    "Mirá, el talle de danza no sale del número de calle: depende de tu pie, y "
    "no quiero mandarte a comprar algo que no te calce. "
    "Queres que una asesora te tome el pie y te asesore con el talle?"
)


def detect_fit_advice(output):
    """Devuelve la frase de calce encontrada, o None si el mensaje está limpio.

    Se mira SOLO el texto que lee la clienta, no las descripciones que vienen
    del catálogo: si la ficha de un producto dice "horma angosta" eso lo
    escribió la tienda, no el bot.
    """
    if output is None:
        return None
    textos = []
    if isinstance(output, dict):
        msgs = output.get("messages")
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict) and isinstance(m.get("text"), str):
                    textos.append(m["text"])
    if not textos:
        if isinstance(output, (dict, list)):
            try:
                textos = [json.dumps(output, ensure_ascii=False, default=str)]
            except Exception:
                textos = [str(output)]
        else:
            textos = [str(output)]
    for t in textos:
        m = _CALCE_RE.search(t)
        if m:
            inicio = max(0, m.start() - 30)
            return t[inicio:m.end() + 30].strip()
    return None


# --- Cupones privados (gift cards) -------------------------------------------
# Regla de negocio (2026-12): un cupon de gift card es PLATA de una clienta
# puntual. La tool `cupones_list` trae todos los cupones activos de la tienda;
# si el modelo ve un codigo de gift card se lo puede dictar a cualquiera que
# pregunte por promos. Se sacan ANTES de que el modelo los vea: lo que el modelo
# no recibe, no lo puede filtrar ni con el prompt roto.
#
# Se considera privado un cupon si:
#   - su codigo empieza con GIFT (la automatizacion de gift cards de Tienda
#     Nube usa "GIFT" + 6 caracteres por defecto), o
#   - admite UN solo uso en total (max_uses == 1): un codigo de un solo uso es
#     personal por definicion, nunca una promo para difundir.
# Solo GIFT, el prefijo de la automatizacion de gift cards. Hubo tambien
# "REGALO" y se saco (2026-12-14): escondia promos PUBLICAS con ese nombre, y en
# diciembre "REGALO10" o "REGALONAVIDAD" es justo lo que la duena usaria. El bot
# habria dicho "no hay promos" sin que nadie se enterara.
PRIVATE_COUPON_PREFIXES = ("GIFT",)
# El "(?!CARDS?\b)" no es un detalle: sin el, "GIFT" + 4 caracteres tambien
# matchea "gift-card-50-000-e8mnx" (el link del producto) y "gift-cards-91oh1"
# (el de la categoria), y enmascarar eso rompe justo el link que el bot tiene
# que mandar para venderlas.
_PRIVATE_CODE_RE = re.compile(r'\bGIFT[-_]?(?!CARDS?\b)[A-Z0-9]{4,}\b', re.IGNORECASE)
_PRIVATE_CODE_MASK = "[codigo privado]"


def mask_private_codes(text):
    """Tapa cualquier codigo con forma de gift card dentro de un texto."""
    if not isinstance(text, str) or not text:
        return text
    return _PRIVATE_CODE_RE.sub(_PRIVATE_CODE_MASK, text)


def is_private_coupon(coupon) -> bool:
    """True si el dict es un cupon que el bot nunca debe mostrar."""
    if not isinstance(coupon, dict) or "code" not in coupon:
        return False
    code = str(coupon.get("code") or "").strip().upper()
    if code.startswith(PRIVATE_COUPON_PREFIXES):
        return True
    try:
        return int(coupon.get("max_uses")) == 1
    except (TypeError, ValueError):
        return False


def strip_private_coupons(obj):
    """Devuelve `obj` sin los cupones privados, en cualquier forma que llegue.

    El puente MCP de n8n puede devolver una lista, un dict que la envuelve
    (`{"content": [{"type": "text", "text": "<json>"}]}`) o texto plano. Se
    recorre todo; el JSON embebido en strings se abre, se filtra y se vuelve a
    cerrar. Si un string no es JSON, se enmascara cualquier codigo con forma de
    gift card: ante la duda, no se muestra.
    """
    if isinstance(obj, list):
        return [strip_private_coupons(x) for x in obj if not is_private_coupon(x)]
    if isinstance(obj, dict):
        return {k: strip_private_coupons(v) for k, v in obj.items()}
    if isinstance(obj, str):
        s = obj.strip()
        if s[:1] in ("[", "{"):
            try:
                parsed = json.loads(s)
            except (ValueError, TypeError):
                parsed = None
            if isinstance(parsed, dict) and is_private_coupon(parsed):
                return "[]"
            if isinstance(parsed, (list, dict)):
                return json.dumps(strip_private_coupons(parsed), ensure_ascii=False)
        return _PRIVATE_CODE_RE.sub(_PRIVATE_CODE_MASK, obj)
    return obj


# --- Cupones vigentes, leidos de Tienda Nube (2026-12) ------------------------
# `cupones_list` iba por el puente MCP de n8n, y ese servidor ya no existe:
# devuelve 404 hasta en el saludo inicial (verificado 2026-12-14). La tool
# devolvia el string de error y el unico cupon activo (MAYORA250, 10% desde
# $250.000) no le llegaba al modelo. Ahora se lee directo de GET /coupons con el
# mismo token del catalogo (tiene lectura de cupones).
#
# Se le pasan al modelo las CONDICIONES en limpio (descuento, compra minima,
# vencimiento), no el JSON crudo de la API, para que no tenga que interpretar
# "min_price": "250000.00".

def _pesos(valor):
    """'250000.00' -> '$250.000'. None si no hay valor."""
    try:
        n = float(valor)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    entero = int(round(n))
    return "$" + f"{entero:,}".replace(",", ".")


def _descuento(c):
    tipo = (c.get("type") or "").lower()
    if tipo == "shipping":
        return "envio gratis"
    if tipo == "percentage":
        try:
            v = float(c.get("value"))
        except (TypeError, ValueError):
            return None
        return ("%d%%" % v) if v == int(v) else ("%s%%" % v)
    if tipo == "absolute":
        return _pesos(c.get("value"))
    return None


def _ids_de(lista):
    ids = set()
    for x in lista or []:
        if isinstance(x, dict):
            x = x.get("id")
        try:
            ids.add(int(x))
        except (TypeError, ValueError):
            pass
    return ids


def _alcance(c, categorias):
    """A que aplica el cupon, dicho como lo entiende la clienta.

    Tienda Nube no tiene "excluir": para que MAYORA250 no aplique a las gift
    cards hay que pasarlo de "toda la tienda" a "todas las categorias menos
    Gift Cards". Si al modelo le llega "solo algunos productos", dice "10% en
    algunos productos" cuando en realidad es casi toda la tienda. Por eso,
    teniendo la lista de categorias, se dice lo que QUEDA AFUERA si es poco, y
    lo que entra si es poco; si no, se avisa sin detallar.
    """
    if c.get("products"):
        return {"solo_algunos_productos": True}
    incluidas = _ids_de(c.get("categories"))
    if not incluidas:
        return {}
    if isinstance(categorias, dict) and categorias:
        afuera = [categorias[i] for i in categorias if i not in incluidas]
        adentro = [categorias[i] for i in categorias if i in incluidas]
        if 0 < len(afuera) <= 3:
            return {"no_aplica_a": afuera}
        if not afuera:
            return {}
        if len(adentro) <= 6:
            return {"solo_en": adentro}
    return {"solo_algunos_productos": True}


def public_coupons(coupons, hoy, categorias=None):
    """Los cupones que el bot puede ofrecer, con sus condiciones en criollo.

    `hoy` es la fecha de Argentina en 'YYYY-MM-DD'. Fuera quedan: los privados
    (gift cards), los desactivados o borrados, los que todavia no empezaron o ya
    vencieron, y los que ya agotaron sus usos. `categorias` ({id: nombre}, todas
    las de la tienda) sirve para decir a que aplica un cupon por categorias.
    """
    if not isinstance(coupons, list):
        return []
    fuera = []
    for c in coupons:
        if not isinstance(c, dict) or not c.get("code"):
            continue
        if is_private_coupon(c):
            continue
        if c.get("valid") is False or c.get("is_deleted") is True:
            continue
        inicio = (c.get("start_date") or "")[:10]
        fin = (c.get("end_date") or "")[:10]
        if inicio and hoy < inicio:
            continue
        if fin and hoy > fin:
            continue
        try:
            if c.get("max_uses") is not None and int(c.get("used") or 0) >= int(c.get("max_uses")):
                continue
        except (TypeError, ValueError):
            pass
        descuento = _descuento(c)
        if not descuento:
            continue
        cupon = {"codigo": str(c["code"]), "descuento": descuento}
        minimo = _pesos(c.get("min_price"))
        if minimo:
            cupon["compra_minima"] = minimo
        tope = _pesos(c.get("max_discount_amount"))
        if tope:
            cupon["descuento_maximo"] = tope
        if fin:
            cupon["vence"] = fin
        if c.get("first_consumer_purchase"):
            cupon["solo_primera_compra"] = True
        cupon.update(_alcance(c, categorias))
        if c.get("includes_shipping") and (c.get("type") or "").lower() != "shipping":
            cupon["incluye_envio"] = True
        fuera.append(cupon)
    return fuera


# --- Pedidos: solo lo que la clienta necesita (2026-12) ----------------------
# La tool `orders` devolvia el pedido CRUDO de Tienda Nube: email, telefono,
# nombre, direcciones de facturacion y envio, y el cupon aplicado. El numero de
# pedido es correlativo, asi que cualquiera que acierte uno le hacia leer al
# modelo los datos de otra clienta. Y con las gift cards, el cupon aplicado es
# un codigo GIFT: el bot lo podia leer en voz alta.
#
# La Regla 4 del prompt pide "informa el estado y listo": para eso alcanza con
# esto. Se arma una lista BLANCA a proposito: un campo nuevo que agregue Tienda
# Nube no entra solo.

_ESTADO_PEDIDO = {"open": "abierto", "closed": "cerrado", "cancelled": "cancelado"}
_ESTADO_PAGO = {"pending": "pendiente", "authorized": "autorizado", "paid": "pagado",
                "abandoned": "abandonado", "refunded": "reembolsado", "voided": "anulado"}
_ESTADO_ENVIO = {"unpacked": "sin preparar", "unfulfilled": "sin preparar",
                 "packed": "preparado", "fulfilled": "despachado",
                 "shipped": "despachado", "delivered": "entregado"}


def simplify_order(order):
    """El estado de un pedido, sin datos personales ni cupones."""
    if not isinstance(order, dict):
        return order
    fuera = {
        "numero": order.get("number"),
        "estado": _ESTADO_PEDIDO.get(order.get("status"), order.get("status")),
        "pago": _ESTADO_PAGO.get(order.get("payment_status"), order.get("payment_status")),
        "envio": _ESTADO_ENVIO.get(order.get("shipping_status"), order.get("shipping_status")),
        "metodo_de_envio": order.get("shipping_option"),
        "codigo_de_seguimiento": order.get("shipping_tracking_number"),
        "link_de_seguimiento": order.get("shipping_tracking_url"),
        "fecha": (order.get("created_at") or "")[:10] or None,
        "productos": [
            {"nombre": p.get("name"), "cantidad": p.get("quantity")}
            for p in (order.get("products") or []) if isinstance(p, dict)
        ] or None,
        "total": _pesos(order.get("total")),
    }
    return {k: v for k, v in fuera.items() if v not in (None, "", [])}


def simplify_orders(result, maximo=3):
    """Aplica simplify_order a lo que devuelva la API (lista, dict o error)."""
    if isinstance(result, list):
        return [simplify_order(o) for o in result[:maximo]]
    if isinstance(result, dict) and ("number" in result or "id" in result):
        return simplify_order(result)
    return result
