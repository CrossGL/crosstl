"""CrossGL definitions in binary64 of C's gamma, Bessel and remainder functions, which no shading language has.

They are the ``double`` forms of :mod:`.special_functions`. The arithmetic, ``sqrt``, ``floor``, ``exp``, ``log``,
``pow``, ``sin`` and ``cos`` they use are those of the target or of :mod:`.libm_binary64`. Each polynomial interpolates the
function at Chebyshev points, computed with 50 digits, with an error below 2^-53; its variable runs from -1 to 1, so
that no terms cancel.

- ``lgamma`` is ``(x - 1)(x - 2)`` times a polynomial from 1 to 3, which keeps the digits near its zeros, the logarithm
  of a product more up to 8, and Stirling's series beyond. ``tgamma`` uses the recurrence, whose steps are exact, up to 20
  and Stirling's formula beyond, with the power in two halves so that it leaves the range of ``double`` only where
  the result does. Both reflect negative operands; ``lgamma`` is accurate in absolute terms near its negative zeros.
- ``j0``, ``j1``, ``y0`` and ``y1`` are polynomials in ``x * x`` below 2, with ``log(x)`` times the first kind for the
  second. From 2 on they have the form ``(P cos(x - c) - Q sin(x - c) / x) / sqrt(x)``, with ``P`` and ``Q`` smooth in
  ``1 / (x * x)``. The sum or the difference of the sine and the cosine that cancels comes from ``cos(2x)``
  when doubling the argument is finite.
- ``remainder`` subtracts the divisor times the powers of two, which is exact, and rounds the quotient to even at a tie.
  ``remquo`` also gives the sign and the low seven bits of that quotient.
"""

from __future__ import annotations

import struct

__all__ = ["SHARED_BINARY64", "SPECIAL_BINARY64"]


def constant(value):
    """``value`` as its two words: an unsuffixed literal reaches GLSL and SPIR-V as a ``float``."""
    low, high = struct.unpack("<II", struct.pack("<d", value))
    return f"packDouble2x32(uvec2(0x{low:08X}u, 0x{high:08X}u))"


# Piece -> the coefficients of its polynomial in t, the constant term first; t runs from -1 to 1 over the piece.
_FITS = {
    "lg1": [
        0.4831289505409809,
        -0.07297994795715304,
        0.015727850268641097,
        -0.003913560937626331,
        0.001049818664454635,
        -0.0002945507015164312,
        8.510090373634476e-05,
        -2.5094328700900636e-05,
        7.511391846837954e-06,
        -2.2742472358027586e-06,
        6.948428393704062e-07,
        -2.138638060528023e-07,
        6.623870571642316e-08,
        -2.0619851263731666e-08,
        6.430366506216791e-09,
        -2.0184741279133343e-09,
        6.5655031582108e-10,
        -2.075322954216366e-10,
        5.030067090605482e-11,
        -1.5936042537298723e-11,
        1.1577613910649688e-11,
        -3.700571132904742e-12,
    ],
    "lg2": [
        0.37957716063055885,
        -0.037331787077249705,
        0.004976288576185802,
        -0.0007523460658796142,
        0.00012181609305914603,
        -2.0582490830156427e-05,
        3.5789630855480136e-06,
        -6.35174172502713e-07,
        1.1445032468769523e-07,
        -2.0863787351334714e-08,
        3.8384629794069976e-09,
        -7.116963737186337e-10,
        1.327168665657836e-10,
        -2.4598267873333703e-11,
        4.629940843530398e-12,
        -1.0332705731012683e-12,
        1.9604702407818708e-13,
    ],
    "stir": [
        0.0833116801042944,
        -2.1605346910994113e-05,
        4.760738197442055e-08,
        -2.7181918840130985e-10,
        2.878638901943211e-12,
        -4.809700318028662e-14,
    ],
    "gam": [
        0.886226925452758,
        0.016169198724442432,
        0.10370336342207531,
        -0.013411850570589875,
        0.009040334940286629,
        -0.0024225953845428616,
        0.0009157859972008522,
        -0.0002968901194636589,
        0.0001009281495315552,
        -3.363759782978775e-05,
        1.1252460979162894e-05,
        -3.7549311137974374e-06,
        1.2528243505116605e-06,
        -4.1796402390642367e-07,
        1.3936537408972555e-07,
        -4.621082883472618e-08,
        1.5405354526915173e-08,
        -5.418174924785315e-09,
        1.8061282213602826e-09,
        -4.036649639172531e-10,
        1.345577050933113e-10,
        -1.242098168930365e-10,
        4.140341351272197e-11,
    ],
    "stg": [
        1.0020854614945178,
        0.0020875476037102883,
        2.0439905987028754e-06,
        -4.2177506901825044e-08,
        -5.1225694266254915e-11,
        7.682831048485207e-12,
        -8.188351038530999e-15,
        -3.556776308188468e-15,
    ],
    "j0": [
        0.5591341444189799,
        -0.3849933108722518,
        0.052713119331380905,
        -0.003059303648232959,
        9.80977640339033e-05,
        -1.9956200212546135e-06,
        2.8053950326178245e-08,
        -2.888620635368717e-10,
        2.2727825844355654e-12,
        -1.4107895771795677e-14,
    ],
    "j1": [
        0.3849933108722518,
        -0.10542623866276182,
        0.009177910944698877,
        -0.0003923910561353918,
        9.978100106274446e-06,
        -1.683237028871338e-07,
        2.022034442186188e-09,
        -1.8180843432926126e-11,
        1.2697253161160923e-13,
        -7.08621919126851e-16,
    ],
    "u0": [
        0.22127203377999174,
        0.23895535502776355,
        -0.052248508993612504,
        0.00373332173358509,
        -0.00013606679408639224,
        3.0301966876018764e-06,
        -4.564214398583816e-08,
        4.966822148084155e-10,
        -4.091223907293311e-12,
        2.640410446550047e-14,
    ],
    "u1": [
        -0.09862339471544956,
        0.08671223464017823,
        -0.01019428886847291,
        0.000512397440133469,
        -1.450673533083916e-05,
        2.6483034037413105e-07,
        -3.3840999420893404e-09,
        3.1999141882506576e-11,
        -2.3312653829139057e-13,
        1.3491025300823954e-15,
    ],
    "p0_0": [
        0.9895234978536378,
        -0.003454622007572829,
        0.00015999217646573075,
        -1.4670576512080073e-05,
        1.8710260884976843e-06,
        -2.9033507374385413e-07,
        5.135172272870547e-08,
        -9.97765483654933e-09,
        2.0815506996940796e-09,
        -4.5982351762382814e-10,
        1.0614750121262948e-10,
        -2.4609776186629197e-11,
        6.064620962152162e-12,
        -2.0859514194690524e-12,
        5.479991420804188e-13,
    ],
    "p0_1": [
        0.9951763158474247,
        -0.0020870497976927427,
        7.055625540595883e-05,
        -5.347201173721903e-06,
        6.087868318093726e-07,
        -8.872963545832457e-08,
        1.5276020897637667e-08,
        -2.966295287921497e-09,
        6.311232686958122e-10,
        -1.4462063830006732e-10,
        3.506706924030723e-11,
        -8.497624084287404e-12,
        2.2366294188936954e-12,
        -8.933120730708754e-13,
        2.5673583957804016e-13,
    ],
    "p0_2": [
        0.9983050376374111,
        -0.0009828585384067997,
        1.866182423809031e-05,
        -9.243528183420615e-07,
        7.689003761837753e-08,
        -8.878738550191808e-09,
        1.2862050079629196e-09,
        -2.2006142606523715e-10,
        4.2826310626716795e-11,
        -9.214052965416926e-12,
        2.073919778969249e-12,
        -5.141338945278414e-13,
        1.9199342489758021e-13,
        -5.4792944598362804e-14,
    ],
    "p0_3": [
        0.9996511732323204,
        -0.0003461558827703593,
        2.6090196125334824e-06,
        -5.909876839460943e-08,
        2.572636693807726e-09,
        -1.7500918372244523e-10,
        1.6519272562277015e-11,
        -1.9972076512887405e-12,
        2.9500618710766e-13,
        -5.881617217233252e-14,
        1.2076563981332707e-14,
    ],
    "q0_0": [
        -0.11555107727208341,
        0.002784712163041026,
        -0.00021077699728365827,
        2.494515333651324e-05,
        -3.753539653232384e-06,
        6.567514052347451e-07,
        -1.2752204756771722e-07,
        2.673193655380384e-08,
        -5.943446207264785e-09,
        1.384967909180142e-09,
        -3.362241588882699e-10,
        8.40837762442155e-11,
        -2.0559574890550468e-11,
        5.385942304640798e-12,
        -2.0841629128565124e-12,
        5.749080289625075e-13,
    ],
    "q0_1": [
        -0.12035672310491163,
        0.0018800479343540183,
        -0.00010910709645438205,
        1.0992047513168192e-05,
        -1.5046025486395718e-06,
        2.504679317309231e-07,
        -4.7781096712799726e-08,
        1.0080530046327478e-08,
        -2.298189613215232e-09,
        5.5746982540414e-10,
        -1.4291254506370057e-10,
        3.807409583999369e-11,
        -9.729609275797308e-12,
        2.746916625002892e-12,
        -1.279683564748364e-12,
        3.8917426472211316e-13,
    ],
    "q0_2": [
        -0.12329027774592793,
        0.0009627261391914121,
        -3.320644349993155e-05,
        2.2794649785827923e-06,
        -2.3488339626884265e-07,
        3.1663670256733257e-08,
        -5.1671151359414165e-09,
        9.727837704250822e-10,
        -2.0469395856261609e-10,
        4.723957115396923e-11,
        -1.170374149528376e-11,
        2.8831545493801227e-12,
        -7.89826188561907e-13,
        3.594057068471039e-13,
        -1.1116003065037943e-13,
    ],
    "q0_3": [
        -0.1246392645460992,
        0.0003554497309600096,
        -5.107287142781218e-06,
        1.6810470479164284e-07,
        -9.45367413257505e-09,
        7.78102930859478e-10,
        -8.526893132571368e-11,
        1.1679998349705942e-11,
        -1.892134551568644e-12,
        3.567968806371531e-13,
        -9.488050693825093e-14,
        2.341822307625587e-14,
    ],
    "p1_0": [
        1.0182040459728607,
        0.0062123670190365925,
        -0.00022556866777563193,
        1.9127342095981268e-05,
        -2.3441815786109604e-06,
        3.5485969943438053e-07,
        -6.16930341273926e-08,
        1.1834032786380222e-08,
        -2.4441294112087193e-09,
        5.355112529033508e-10,
        -1.2278269010451122e-10,
        2.8319959434606505e-11,
        -6.944127186064888e-12,
        2.371998642936773e-12,
        -6.208156910214598e-13,
    ],
    "p1_1": [
        1.0082130401848388,
        0.003620782072682642,
        -9.567962185209784e-05,
        6.709987617037612e-06,
        -7.351470825192289e-07,
        1.0467858165851578e-07,
        -1.7738192487851503e-08,
        3.4045664061352797e-09,
        -7.178962196146954e-10,
        1.6331523499695836e-10,
        -3.936565912422887e-11,
        9.499201915788124e-12,
        -2.4895805469151526e-12,
        9.878972258025906e-13,
        -2.8302078869363853e-13,
    ],
    "p1_2": [
        1.0028481958746174,
        0.0016643322739877521,
        -2.4564633982770023e-05,
        1.1241538051522118e-06,
        -8.998148353334696e-08,
        1.0156487105292832e-08,
        -1.4491972673993753e-09,
        2.4526973575716105e-10,
        -4.7339620007453985e-11,
        1.0119251458118108e-11,
        -2.2670316286287117e-12,
        5.595785830270511e-13,
        -2.0768877789046027e-13,
        5.908809890205074e-14,
    ],
    "p1_3": [
        1.0005824132191066,
        0.0005789658794668971,
        -3.3737976811525453e-06,
        7.038270629794259e-08,
        -2.942997895019933e-09,
        1.9551660972508757e-10,
        -1.8170382453350647e-11,
        2.1730918059636037e-12,
        -3.1839626937639186e-13,
        6.299888427353099e-14,
        -1.2870452845806627e-14,
    ],
    "q1_0": [
        0.36124663721535744,
        -0.004187924220647489,
        0.00028032680314672714,
        -3.149625135579317e-05,
        4.601471564578367e-06,
        -7.895930045459419e-07,
        1.5117864308859322e-07,
        -3.135241652017045e-08,
        6.911306067224786e-09,
        -1.599198834493813e-09,
        3.8591201784835177e-10,
        -9.602000675571314e-11,
        2.3392001621955278e-11,
        -6.103968624993869e-12,
        2.3477626189385546e-12,
        -6.456738151990855e-13,
    ],
    "q1_1": [
        0.36836147317860685,
        -0.0027378483889275726,
        0.0001402192378750769,
        -1.341538396479802e-05,
        1.7845813491525102e-06,
        -2.9165477860041344e-07,
        5.49180195269002e-08,
        -1.1472425183693016e-08,
        2.5957044476662623e-09,
        -6.274945690134842e-10,
        1.5938263244391975e-10,
        -3.9927559716466654e-11,
        1.090173842321569e-11,
        -4.62992336025235e-12,
        1.371325765229228e-12,
    ],
    "q1_2": [
        0.3725860459447549,
        -0.001370008045237055,
        4.152823738695413e-05,
        -2.703627879149102e-06,
        2.7070295889552637e-07,
        -3.583862598139279e-08,
        5.775651949035551e-09,
        -1.0774298262161576e-09,
        2.254901363263326e-10,
        -5.161148228975214e-11,
        1.2165520330068798e-11,
        -3.1598106660135406e-12,
        1.2705977167074087e-12,
        -3.7669023136551076e-13,
    ],
    "q1_3": [
        0.3744940103045204,
        -0.0004995038975159704,
        6.278708499938366e-06,
        -1.9545619374958897e-07,
        1.066367627664886e-08,
        -8.61265656022141e-10,
        9.316534758325161e-11,
        -1.257555826810014e-11,
        2.0384407479497617e-12,
        -4.4953684725952667e-13,
        9.911833851448004e-14,
    ],
}

_PI = constant(3.141592653589793)
_LOG_PI = constant(1.1447298858494002)
_HALF_LOG_TAU = constant(0.9189385332046728)
_ROOT_TAU = constant(2.5066282746310002)
_TWO_OVER_PI = constant(0.6366197723675814)
_INFINITY = "packDouble2x32(uvec2(0u, 0x7FF00000u))"
_NAN = "packDouble2x32(uvec2(0u, 0x7FF80000u))"


def _horner(piece):
    """The polynomial of ``piece`` in ``t``."""
    coefficients = _FITS[piece]
    text = constant(coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        text = f"({text} * t + {constant(coefficient)})"
    return text


def _waves(order):
    """The Bessel functions of ``order`` for ``x >= 2``."""
    pieces = []
    for number, (low, high) in enumerate(((2, 3), (3, 5), (5, 10), (10, None))):
        far = 1.0 / high**2 if high else 0.0
        near = 1.0 / low**2
        test = f"if (x < {float(high)}) " if high else ""
        pieces.append(
            f"{test}{{\n        double t = (u - {constant((near + far) / 2)}) * {constant(2 / (near - far))};\n"
            f"        p = {_horner(f'p{order}_{number}')};\n        q = {_horner(f'q{order}_{number}')};\n    }}"
        )
    if order == 0:
        waves = "double c = near + far;\n    double s = far - near;"
        sign, comparison = "-", "<"
    else:
        waves = "double c = far - near;\n    double s = -far - near;"
        sign, comparison = "", ">"
    # From 2^512 on, 1/x^2 rounds away when subtracted from the final interval's centre.
    # Scale the square root by an exact power of two so pi*x cannot overflow.
    return f"""double {{p}}waves{order}(double x, bool second) {{
    double u = x < {constant(2.0**512)} ? 1.0 / (x * x) : 0.0;
    double p;
    double q;
    {' else '.join(pieces)}
    q = q / x;
    dvec2 phase = {{p}}bessel_phase(x);
    double far = phase.x;
    double near = phase.y;
    {waves}
    if (x < {constant(2.0**1023)}) {{
        double z = {sign}cos(x + x);
        if (near * far {comparison} 0.0) {{
            c = z / s;
        }} else {{
            s = z / c;
        }}
    }}
    return (second ? p * s + q * c : p * c - q * s) / (2.0 * sqrt({_PI} * (x * 0.25)));
}}"""


def _small(order, second):
    """The Bessel function of ``order`` for ``0 <= x < 2``, over ``x`` for the first order."""
    kind = "u" if second else "j"
    return (
        f"double {{p}}{'second' if second else 'first'}{order}(double x) {{\n"
        f"    double t = x * x * 0.5 - 1.0;\n    return {_horner(f'{kind}{order}')};\n}}"
    )


# The functions that several definitions call.
SHARED_BINARY64 = {
    # On targets with no native double trigonometry, libm_binary64 specializes
    # this helper to reduce x modulo pi/2 just once.
    "bessel_phase": (
        """dvec2 {p}bessel_phase(double x) {
    return dvec2(sin(x), cos(x));
}"""
    ),
    "waves0": _waves(0),
    "waves1": _waves(1),
    "first0": _small(0, False),
    "first1": _small(1, False),
    "second0": _small(0, True),
    "second1": _small(1, True),
    # The distance of ``a >= 0`` from the nearest integer, as the sine of its product with pi.
    "wave_of_pi": (
        f"double {{p}}wave_of_pi(double a) {{\n    double r = a - floor(a);\n"
        f"    r = r > 0.5 ? 1.0 - r : r;\n    return sin({_PI} * r);\n}}"
    ),
    "log_gamma_f64": (
        f"""double {{p}}log_gamma_f64(double x) {{
    if (x >= 8.0) {{
        if (x > {constant(1e17)}) {{
            return x * (log(x) - 1.0);
        }}
        double t = 128.0 / (x * x) - 1.0;
        return ((x - 0.5) * log(x) - x + {_HALF_LOG_TAU}) + {_horner("stir")} / x;
    }}
    double y = x < 1.0 ? x + 1.0 : x;
    double product = 1.0;
    for (int i = 0; i < 6 && y >= 3.0; i++) {{
        y = y - 1.0;
        product = product * y;
    }}
    double value;
    if (y < 2.0) {{
        double t = 2.0 * y - 3.0;
        value = {_horner("lg1")};
    }} else {{
        double t = 2.0 * y - 5.0;
        value = {_horner("lg2")};
    }}
    if (x < 1.0) {{
        return x * (x - 1.0) * value - log(x);
    }}
    value = (y - 1.0) * (y - 2.0) * value;
    return x < 3.0 ? value : value + log(product);
}}"""
    ),
}

_KIND = "f64"


def _remainder(start="", ending=""):
    """The body of ``remainder``. ``count`` holds the low bits of the quotient's size when ``ending`` runs."""
    return f"""{start}
    double a = abs(x);
    double b = abs(y);
    uint high = unpackDouble2x32(a).y;
    if (high >= 0x7FF00000u || b == 0.0 || isnan(y)) {{
        return {_NAN};
    }}
    if (a == 0.0 || unpackDouble2x32(b).y >= 0x7FF00000u) {{
        return x;
    }}
    int steps = 0;
    double part = b;
    for (int i = 0; i < 2100 && part <= a * 0.5; i++) {{
        part = part * 2.0;
        steps = steps + 1;
    }}
    uint count = 0u;
    for (int i = steps; i >= 0; i--) {{
        count = count << 1u;
        if (a >= part) {{
            a = a - part;
            count = count | 1u;
        }}
        part = part * 0.5;
    }}
    if (a > b - a || (a == b - a && (count & 1u) != 0u)) {{
        a = a - b;
        count = count + 1u;
    }}
{ending}    uvec2 words = unpackDouble2x32(a);
    return packDouble2x32(uvec2(words.x, words.y ^ (unpackDouble2x32(x).y & 0x80000000u)));"""


def _bessel(order, second):
    name = "abs(x)" if not second else "x"
    zero = f"if (isnan(x)) {{\n        return x;\n    }}\n    double a = {name};"
    if not second:
        value = f"{{p}}first{order}(a)" + (" * a" if order else "")
        body = f"double value = a < 2.0 ? {value} : {{p}}waves{order}(a, false);"
        result = "x < 0.0 ? -value : value" if order else "value"
        if order:
            zero += "\n    if (a == 0.0) {\n        return $J1_ZERO;\n    }"
            infinite = "packDouble2x32(uvec2(0u, unpackDouble2x32(x).y & 0x80000000u))"
        else:
            infinite = "0.0"
    else:
        zero += f"\n    if (a <= 0.0) {{\n        return a == 0.0 ? -{_INFINITY} : {_NAN};\n    }}"
        if order:
            # Here 1/a overflows but the leading term -2/(pi*a) can still fit.
            # All terms of order a*log(a) or smaller round away at this scale.
            zero += f"\n    if (a <= {constant(2.0**-1024)}) {{\n        return -{_TWO_OVER_PI} / a;\n    }}"
        near = (
            f"{_TWO_OVER_PI} * log(a) * {{p}}first0(a) + {{p}}second0(a)"
            if order == 0
            else f"{_TWO_OVER_PI} * (log(a) * {{p}}first1(a) * a - 1.0 / a) + a * {{p}}second1(a)"
        )
        body = f"double value = a < 2.0 ? {near} : {{p}}waves{order}(a, true);"
        result, infinite = "value", "0.0"
    return f"""
    {zero}
    if (a == {_INFINITY}) {{
        return {infinite};
    }}
    {body}
    return {result};"""


# The definitions of one component, in the form of :data:`.builtin_definitions._COMPONENTS`.
SPECIAL_BINARY64 = {
    "j0.d": (_KIND, "T", "T x", _bessel(0, False)),
    "j1.d": (_KIND, "T", "T x", _bessel(1, False)),
    "y0.d": (_KIND, "T", "T x", _bessel(0, True)),
    "y1.d": (_KIND, "T", "T x", _bessel(1, True)),
    "lgamma.d": (
        _KIND,
        "T",
        "T x",
        f"""
    if (isnan(x)) {{
        return x;
    }}
    double a = abs(x);
    if (a > {constant(1.7976931348623157e308)} || (x <= 0.0 && floor(a) == a)) {{
        return {_INFINITY};
    }}
    if (x == 1.0 || x == 2.0) {{
        return 0.0;
    }}
    if (x > 0.0) {{
        return {{p}}log_gamma_f64(a);
    }}
    if (a < {constant(1e-17)}) {{
        return -log(a);
    }}
    return ({_LOG_PI} - log(a * {{p}}wave_of_pi(a))) - {{p}}log_gamma_f64(a);""",
    ),
    "tgamma.d": (
        _KIND,
        "T",
        "T x",
        f"""
    if (isnan(x)) {{
        return x;
    }}
    if (x == 0.0) {{
        return packDouble2x32(uvec2(0u, unpackDouble2x32(x).y | 0x7FF00000u));
    }}
    double a = abs(x);
    if (x < 0.0 && floor(x) == x) {{
        return {_NAN};
    }}
    if (a <= 20.0) {{
        double y = x;
        double over = 1.0;
        double under = 1.0;
        for (int i = 0; i < 24; i++) {{
            if (y >= 2.0) {{
                y = y - 1.0;
                over = over * y;
            }} else if (y < 1.0) {{
                under = under * y;
                y = y + 1.0;
            }}
        }}
        double t = 2.0 * y - 3.0;
        return over * {_horner("gam")} / under;
    }}
    if (x > 186.0) {{
        return {_INFINITY};
    }}
    double value = 0.0;
    if (a <= 186.0) {{
        double t = 40.0 / a - 1.0;
        double series = {_ROOT_TAU} * {_horner("stg")};
        double power = pow(a, 0.5 * a - 0.25);
        if (x > 0.0) {{
            return series * power * exp(-a) * power;
        }}
        value = {_PI} / (a * {{p}}wave_of_pi(a)) / (series * power) * exp(a) / power;
    }}
    return floor(a) * 0.5 == floor(floor(a) * 0.5) ? -value : value;""",
    ),
    "remainder.d": (_KIND, "T", "T x, T y", _remainder()),
    "remquo.d": (
        _KIND,
        "T",
        "T x, T y, out I quotient",
        _remainder(
            "\n    quotient = 0;",
            "    quotient = int(count & 0x7Fu);\n"
            "    if (((unpackDouble2x32(x).y ^ unpackDouble2x32(y).y) >> 31u) == 1u) {\n"
            "        quotient = -quotient;\n"
            "    }\n",
        ),
    ),
    "sincospi.d": (
        _KIND,
        "void",
        "T x, out T s, out T c",
        "s = sinpi(x);\n    c = cospi(x);",
    ),
}
