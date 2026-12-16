"""Verifica el CABLEADO en main.py, no solo los modulos que usa.

Motivo: `test_turn_state.py` prueba el mecanismo de idempotencia con un
derivhumano de mentira, asi que no detectaria que main.py dejara de cablearlo
-que es exactamente la forma del bug que sobrevivio mes y medio: el modulo
andaba, el uso no-.

Como main.py no es importable sin las dependencias del servicio, se parsea con
`ast` y se comparan posiciones en el archivo.
"""
import ast
import sys
from pathlib import Path

import pytest

MAIN = Path(__file__).resolve().parent.parent / "orchestrator_service" / "main.py"
ARBOL = ast.parse(MAIN.read_text(encoding="utf-8"))


def _funcion(nombre):
    for n in ast.walk(ARBOL):
        if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef)) and n.name == nombre:
            return n
    pytest.fail(f"no existe la funcion {nombre} en main.py")


def _lineas_llamando(nodo, funcion):
    return [n.lineno for n in ast.walk(nodo)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == funcion]


def _lineas_metodo(nodo, metodo):
    return [n.lineno for n in ast.walk(nodo)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == metodo]


def test_chat_resetea_el_turno_antes_de_correr_el_agente():
    chat = _funcion("chat_endpoint")
    resets = _lineas_llamando(chat, "reset_turn")
    invokes = _lineas_metodo(chat, "ainvoke")
    assert resets, "chat_endpoint no llama reset_turn: la idempotencia queda sin estado"
    assert invokes, "chat_endpoint no llama ainvoke"
    assert min(resets) < min(invokes), (
        f"reset_turn (linea {min(resets)}) tiene que ir ANTES del primer "
        f"ainvoke (linea {min(invokes)})")


def test_derivhumano_marca_antes_del_primer_await():
    deriv = _funcion("derivhumano")
    marcas = _lineas_llamando(deriv, "mark_once")
    awaits = [n.lineno for n in ast.walk(deriv) if isinstance(n, ast.Await)]
    assert marcas, "derivhumano no llama mark_once: la guarda no marca nada"
    assert awaits, "derivhumano no tiene awaits"
    assert min(marcas) < min(awaits), (
        f"mark_once (linea {min(marcas)}) tiene que ir antes del primer await "
        f"(linea {min(awaits)}): si no, dos tools en paralelo mandan dos mails")


def test_derivhumano_consulta_la_guarda_antes_de_marcar():
    deriv = _funcion("derivhumano")
    assert min(_lineas_llamando(deriv, "get_once")) < min(_lineas_llamando(deriv, "mark_once"))


def test_derivhumano_limpia_la_marca_solo_en_el_manejador_de_error():
    # No alcanza con que clear_once exista en algun lado: tiene que estar DENTRO
    # del except. Si alguien lo moviera al camino feliz, borraria la marca
    # despues de mandar el mail y un segundo llamado mandaria otro.
    deriv = _funcion("derivhumano")
    en_except = []
    for n in ast.walk(deriv):
        if isinstance(n, ast.ExceptHandler):
            en_except += _lineas_llamando(n, "clear_once")
    todos = _lineas_llamando(deriv, "clear_once")
    assert en_except, ("clear_once tiene que estar en el except: sin eso, un "
                       "fallo de SMTP deja la marca puesta y el equipo nunca se "
                       "entera de esa clienta")
    assert todos == en_except, (
        f"hay clear_once fuera del except (lineas {sorted(set(todos) - set(en_except))}): "
        "borrar la marca en el camino feliz habilita un segundo mail")


def test_el_contextvar_inerte_no_volvio():
    # La forma vieja (ContextVar reasignado dentro de la tool) era decorativa.
    assert "current_turn_handoff_result" not in MAIN.read_text(encoding="utf-8")


def test_el_prompt_no_tiene_llaves_sueltas():
    # sys_template es un f-string: una llave de mas no rompe la sintaxis pero
    # corrompe el prompt en silencio.
    nodo = next((n for n in ast.walk(ARBOL) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "sys_template" for t in n.targets)), None)
    assert nodo is not None, "no se encontro sys_template"
    ctx = {"SHIPPING_PARTNERS": "x", "current_time": "x", "customer_name": "x",
           "store_address": "x", "store_catalog": "x", "store_description": "x",
           "store_name": "x", "store_website": "x"}
    prompt = eval(compile(ast.Expression(nodo.value), "<s>", "eval"), {}, ctx)
    import re
    sueltas = set(re.findall(r"\{[a-zA-Z_][a-zA-Z0-9_]*\}", prompt))
    # format_instructions es preexistente: SystemMessage no es un template, asi
    # que el .partial() nunca lo reemplaza. Documentado, no se toca.
    assert sueltas <= {"{format_instructions}"}, f"placeholders inesperados: {sueltas}"


def test_el_prompt_solo_rutea_bolsos_por_categoria():
    """Guarda contra reintroducir el ruteo por categoria sin evals.

    Se intento (d27a8fb, 19385f0) y se revirtio: medido con el modelo real, la
    instruccion enfatica de "Accesorios para el pie" arrastraba todo lo que
    suena a accesorio de puntas, y el bot dejaba de encontrar el Endurecedor
    SHOE GLUE (4/4) y la Bolsa de Malla MESH BAGS (4/4), que hoy SI encuentra.
    Dos intentos de acotarla arreglaron un caso y rompieron otro.

    Si alguien vuelve a instruirlo, que sea con un set de evals de ruteo
    adelante. Este test existe para que ese cambio sea deliberado y no se
    cuele: borralo en el mismo commit que suma las evals.
    """
    texto = MAIN.read_text(encoding="utf-8")
    assert 'search_by_store_category("Bolsos")' in texto, (
        "el ruteo de bolsos/mochilas es el unico probado en produccion")
    for sin_evals in ('search_by_store_category("Accesorios para el pie")',
                      'search_by_store_category("Punteras")'):
        assert sin_evals not in texto, (
            f"el prompt volvio a instruir {sin_evals} sin evals de ruteo: "
            "eso rompe endurecedor y bolsa de red, que hoy funcionan")


def _nombres_llamados(nodo):
    return [n.func.id for n in ast.walk(nodo)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]


def test_el_rescate_por_categoria_esta_en_las_busquedas_de_texto():
    """El arreglo del caso Luisina vive en el CODIGO, no en el prompt.

    Se intento desde el prompt (d27a8fb, 19385f0) y rompia el endurecedor y la
    bolsa de red. Aca no puede: el rescate solo corre cuando la busqueda de
    texto ya devolvio cero.
    """
    for tool in ("search_specific_products", "search_by_category"):
        llamados = _nombres_llamados(_funcion(tool))
        assert "buscar_por_categoria_equivalente" in llamados, (
            f"{tool} perdio el rescate por categoria: 'dedales' vuelve a "
            "contestar 'no tenemos' teniendo 6 productos con stock")


def test_el_rescate_corre_antes_que_la_busqueda_ampliada():
    # Si corriera despues, "protectores de dedos" se quedaria con el resultado
    # de la ampliada, que devuelve protectores de ZAPATILLAS.
    for tool in ("search_specific_products", "search_by_category"):
        f = _funcion(tool)
        rescate = min(_lineas_llamando(f, "buscar_por_categoria_equivalente"))
        ampliada = min(_lineas_llamando(f, "buscar_ampliado"))
        assert rescate < ampliada, f"{tool}: el rescate quedo despues de la ampliada"


def test_el_rescate_solo_corre_con_la_busqueda_vacia():
    # La garantia de que no puede romper nada de lo que hoy funciona.
    import re
    cuerpo = MAIN.read_text(encoding="utf-8")
    for bloque in re.findall(r"if isinstance\(result, list\) and not result:(.*?)\n    if isinstance",
                             cuerpo, re.S):
        assert "buscar_por_categoria_equivalente" in bloque
    assert cuerpo.count("if isinstance(result, list) and not result:") == 2


# --- guardia de consejos de calce (2026-11) ---------------------------------
# El prompt prohibe opinar sobre calce y este guardia lo hace cumplir. Medido
# con descripciones iguales a las de produccion: inventaba conversiones de talle
# ("el 38 equivale a 5 1/2") en 2 de 4 corridas, y ahora en 0.
# Estos tests existen para que el guardia no se desconecte sin que nos demos
# cuenta: una llamada que no esta cambia el comportamiento sin romper ningun
# test de unidad.

def test_el_guardia_de_calce_corre_sobre_la_respuesta():
    chat = _funcion("chat_endpoint")
    assert _lineas_llamando(chat, "detect_fit_advice"), \
        "nadie chequea el consejo de calce en /chat"


def test_el_guardia_de_calce_reintenta_y_tiene_red():
    chat = _funcion("chat_endpoint")
    guardias = _lineas_llamando(chat, "detect_fit_advice")
    assert len(guardias) >= 2, \
        "el guardia de calce tiene que chequear de nuevo DESPUES del reintento"
    nombres = {n.id for n in ast.walk(chat) if isinstance(n, ast.Name)}
    assert "FIT_RETRY_HINT" in nombres, "no se le avisa al modelo que se equivoco"
    assert "FIT_FALLBACK_TEXT" in nombres, "no hay red si insiste tras el reintento"


def test_el_guardia_de_calce_corre_despues_de_tener_la_respuesta():
    chat = _funcion("chat_endpoint")
    invocaciones = _lineas_metodo(chat, "ainvoke")
    guardias = _lineas_llamando(chat, "detect_fit_advice")
    assert invocaciones and guardias
    assert min(guardias) > min(invocaciones), \
        "el guardia tiene que mirar la respuesta YA generada"


def test_el_guardia_no_lee_el_json_crudo():
    # Si se le pasa el string crudo, el guardia lee tambien las descripciones
    # del catalogo y una ficha que diga "horma angosta" lo dispara sin que el
    # bot haya opinado nada.
    chat = _funcion("chat_endpoint")
    for n in ast.walk(chat):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == "detect_fit_advice"):
            assert n.args, "detect_fit_advice sin argumentos"
            arg = n.args[0]
            assert isinstance(arg, ast.Call) and getattr(arg.func, "id", "") == \
                "_parse_output_para_guardia", \
                "hay que normalizar el output antes de pasarlo al guardia"


# --- cupones y pedidos (2026-12-14) -------------------------------------------

def test_cupones_list_ya_no_depende_de_n8n():
    # El servidor n8n devuelve 404: la tool estaba muerta sin que nadie lo viera.
    f = _funcion("cupones_list")
    assert not _lineas_llamando(f, "call_mcp_tool"), "cupones_list volvio a usar n8n"
    assert _lineas_llamando(f, "public_coupons"), "falta filtrar los cupones vigentes"
    assert _lineas_llamando(f, "strip_private_coupons"), "falta la barrera de gift cards"


def test_cupones_list_conserva_su_docstring():
    # Es lo que el modelo lee para decidir cuando llamarla: cambiarlo mueve el ruteo.
    f = _funcion("cupones_list")
    assert ast.get_docstring(f) == "List active coupons and discounts from Tienda Nube via n8n MCP."


def test_orders_no_le_pasa_el_pedido_crudo_al_modelo():
    f = _funcion("orders")
    assert _lineas_llamando(f, "simplify_orders"), \
        "orders devuelve el pedido crudo: datos personales y cupon aplicado"


def test_orders_solo_acepta_numero_exacto():
    # q="a" devolvio 9 pedidos de otras clientas: Tienda Nube busca por texto.
    f = _funcion("orders")
    src = ast.unparse(f)
    assert "isdigit" in src, "orders acepta texto: busca pedidos ajenos por nombre"
    assert "number" in src, "orders no filtra por numero exacto"


def test_cupones_list_siempre_avisa_de_las_promos_de_instagram():
    # La regla del prompt sola no alcanzo: con MAYORA250 por categorias el bot
    # dejo de mencionar las promos de Instagram (0/6). La nota va siempre.
    src = ast.unparse(_funcion("cupones_list"))
    assert src.count("Instagram") >= 2, "cupones_list ya no avisa de las promos de Instagram"


# --- combos (2026-12-16) -------------------------------------------------------

def test_las_dos_busquedas_apartan_los_combos_antes_del_rescate():
    # Si se apartaran DESPUES de mirar si vino vacia, el rescate no correria con
    # "bolsa de red" (solo combos) y la Bolsa de Malla desaparecia.
    for nombre in ("search_specific_products", "search_by_category"):
        f = _funcion(nombre)
        apartar = _lineas_llamando(f, "_apartar_combos")
        rescate = _lineas_llamando(f, "buscar_por_categoria_equivalente")
        assert apartar and rescate, nombre
        assert min(apartar) < min(rescate), nombre


def test_la_ampliada_tambien_aparta_los_combos():
    assert _lineas_llamando(_funcion("buscar_ampliado"), "_apartar_combos")


def test_cupones_list_trae_los_combos_vigentes():
    src = ast.unparse(_funcion("cupones_list"))
    # trae los combos DE LA CATEGORIA (los kits no entran en la busqueda de texto)
    assert "combos_vigentes" in src and "_combos_de_categoria" in src


def test_chat_guarda_el_texto_de_la_clienta_antes_del_agente():
    # _apartar_combos lo lee: si la clienta habla de una promo, los combos van
    # primero aunque el modelo busque "media punta" sin "combo".
    chat = _funcion("chat_endpoint")
    reset = _lineas_llamando(chat, "reset_turn")
    marca = [n.lineno for n in ast.walk(chat)
             if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "mark_once"
             and n.args and getattr(n.args[0], "id", "") == "TEXTO_CLIENTA"]
    agente = _lineas_metodo(chat, "ainvoke")
    assert reset and marca and agente
    assert min(reset) < min(marca) < min(agente)


def test_apartar_combos_mira_lo_que_escribio_la_clienta():
    src = ast.unparse(_funcion("_apartar_combos"))
    assert "TEXTO_CLIENTA" in src and "pide_combo" in src


def test_la_cache_de_busqueda_separa_a_quien_pidio_combo():
    # La cache es global (Redis, 180s) y el resultado depende del texto de la
    # clienta: sin esto se cruzaban resultados entre clientas.
    for nombre in ("search_specific_products", "search_by_category"):
        src = ast.unparse(_funcion(nombre))
        assert ":combo" in src and "TEXTO_CLIENTA" in src, nombre



# --- kits (2026-12-16) ------------------------------------------------------------
# Los kits de Tienda Nube NO entran en la busqueda por texto: medido, no
# aparecieron ni buscando el nombre exacto de sus componentes. Solo por categoria.

def test_las_busquedas_traen_combos_de_la_categoria_antes_del_rescate():
    for nombre in ("search_specific_products", "search_by_category"):
        f = _funcion(nombre)
        sumar = _lineas_llamando(f, "_sumar_combos_pedidos")
        rescate = _lineas_llamando(f, "buscar_por_categoria_equivalente")
        assert sumar and rescate, nombre
        assert min(sumar) < min(rescate), nombre


def test_simplify_product_describe_los_kits():
    src = ast.unparse(_funcion("simplify_product"))
    assert "is_kit" in src and "kit_variants_text" in src
