"""Write the engine's weight image from an hls4ml model graph.

hls4ml is used as a front end only: it parses the network and carries each layer's fixed-point
types; this script checks that the network is one the engine can run and writes the same flash
image and layer table that model.py does. No hls4ml backend or HLS tool is involved.

    import hls4ml, tools.from_hls4ml as conv
    hmodel = hls4ml.converters.convert_from_keras_model(keras_model, hls_config=cfg, ...)
    net, params = conv.convert(hmodel)
    conv.write(net, params, 'out_dir')       # flash.bin, layers.vh

What the engine needs, and so what the hls4ml configuration must say (per layer name):
  input            result ufixed<8,0>                       pixels are value / 256
  conv / dense     weight fixed<8,I>, any I                 one type per layer, weights exact in it
  ReLU after it    result ufixed<8,I,TRN,SAT>               truncate and saturate
  last layer       result fixed<8,I,TRN,SAT>, no ReLU
Layers: 3x3 convolution with stride 1 and padding 1, or dense; each optionally followed by ReLU
(required except on the last) and, for convolutions, 2x2 max pooling with stride 2. Output
channel counts must be multiples of 16. Batch normalisation must already be folded in.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model  # noqa: E402


class Unsupported(ValueError):
    pass


def _need(cond, layer, text):
    if not cond:
        raise Unsupported(f'{layer.name} ({layer.class_name}): {text}')


def _frac(prec):
    return prec.width - prec.integer


def _trn_sat(prec):
    return prec.rounding_mode.name == 'TRN' and prec.saturation_mode.name == 'SAT'


def _exact_int(data, frac, lo, hi, layer, what):
    v = np.asarray(data, np.float64) * 2.0 ** frac
    r = np.round(v)
    _need(np.array_equal(v, r), layer, f'{what} are not multiples of 2^-{frac}; quantize them to the declared type first')
    _need(r.min() >= lo and r.max() <= hi, layer, f'{what} do not fit: range {r.min():.0f}..{r.max():.0f}, allowed {lo}..{hi}')
    return r.astype(np.int64)


def convert(hmodel):
    """Returns (net, params): a model.py network description and its integer parameters."""
    layers = list(hmodel.get_layers())
    inp = layers[0]
    _need(inp.class_name == 'Input', inp, 'the first layer must be the input')
    shape = list(inp.get_output_variable().shape)
    _need(len(shape) == 3, inp, f'input must be height x width x channels, got {shape}')
    p = inp.get_output_variable().type.precision
    _need(p.width == 8 and p.integer == 0 and not p.signed, inp, f'input type must be ufixed<8,0>, got {p}')
    h, w, c = shape
    fa, spatial = 8, (h, w, c)          # spatial: shape at the flatten, for reordering dense inputs
    net_layers, params, blocks, i = [], [], [], 1
    while i < len(layers):
        l = layers[i]
        if l.class_name == 'Reshape':
            i += 1
            continue
        _need(l.class_name in ('Conv2D', 'Dense'), l, 'only 3x3 convolutions and dense layers are supported')
        act = pool = None
        j = i + 1
        if j < len(layers) and layers[j].class_name == 'Activation':
            act, j = layers[j], j + 1
        if j < len(layers) and layers[j].class_name == 'Pooling2D':
            pool, j = layers[j], j + 1
        blocks.append((l, act, pool))
        i = j
    for n, (l, act, pool) in enumerate(blocks):
        last = n == len(blocks) - 1
        g = l.get_attr
        W, b = l.get_weights('weight'), l.get_weights('bias')
        fw = _frac(W.type.precision)
        _need(W.type.precision.width == 8 and W.type.precision.signed, l, f'weight type must be fixed<8,I>, got {W.type.precision}')
        if l.class_name == 'Conv2D':
            _need(g('data_format') == 'channels_last', l, 'expected channels_last data from hls4ml')
            _need((g('filt_height'), g('filt_width')) == (3, 3), l, 'kernel must be 3x3')
            _need((g('stride_height'), g('stride_width')) == (1, 1), l, 'stride must be 1')
            _need([g('pad_top'), g('pad_bottom'), g('pad_left'), g('pad_right')] == [1] * 4, l, 'padding must be 1 on every side')
            _need(g('dilation') in (1, [1, 1], (1, 1)), l, 'dilation must be 1')
            _need(spatial is not None, l, 'a convolution cannot follow a dense layer')
            Wi = _exact_int(W.data, fw, -128, 127, l, 'weights').transpose(3, 2, 0, 1)      # -> [out, in, ky, kx]
            cout = g('n_filt')
        else:
            Wi = _exact_int(W.data, fw, -128, 127, l, 'weights').T                           # -> [out, in]
            if spatial is not None:      # hls4ml flattens [h, w, c]; the engine reads [c, h, w]
                sh, sw, sc = spatial
                Wi = Wi.reshape(-1, sh, sw, sc).transpose(0, 3, 1, 2).reshape(Wi.shape[0], -1)
                spatial = None
            Wi = Wi[:, :, None, None]
            cout = g('n_out')
        _need(cout % model.P == 0, l, f'{cout} outputs: must be a multiple of {model.P}')
        bi = _exact_int(b.data, fa + fw, -2 ** 31, 2 ** 31 - 1, l, 'biases')
        if last:
            _need(act is None and pool is None, l, 'the last layer must have no activation or pooling')
            res = l.get_output_variable().type.precision
            _need(res.width == 8 and res.signed, l, f'result type must be fixed<8,I,TRN,SAT>, got {res}')
            _need(_trn_sat(res), l, f'result type must truncate and saturate (TRN, SAT), got {res}')
        else:
            _need(act is not None and act.get_attr('activation') == 'relu', l, 'must be followed by ReLU')
            res = act.get_output_variable().type.precision
            _need(res.width == 8 and not res.signed, act, f'result type must be ufixed<8,I,TRN,SAT>, got {res}')
            _need(_trn_sat(res), act, f'result type must truncate and saturate (TRN, SAT), got {res}')
        if pool is not None:
            pg = pool.get_attr
            _need(l.class_name == 'Conv2D', pool, 'pooling must follow a convolution')
            _need(pg('pool_op') == 'Max' and (pg('pool_height'), pg('pool_width'), pg('stride_height'), pg('stride_width')) == (2, 2, 2, 2)
                  and [pg('pad_top'), pg('pad_bottom'), pg('pad_left'), pg('pad_right')] == [0] * 4, pool, 'pooling must be 2x2 max with stride 2 and no padding')
            pp = pool.get_output_variable().type.precision
            _need((pp.width, pp.integer, pp.signed) == (res.width, res.integer, res.signed), pool, f'pooling changes the type: {res} -> {pp}')
        shift = fa + fw - _frac(res)
        _need(0 <= shift <= 255, l, f'shift would be {shift}: the result type has more fraction bits than input x weight')
        if l.class_name == 'Conv2D':
            net_layers.append(model.conv(cout, pool=pool is not None))
            sh, sw, _ = spatial
            spatial = (sh // 2, sw // 2, cout) if pool is not None else (sh, sw, cout)
        else:
            net_layers.append(model.fc(cout))
        params.append((Wi, bi, shift))
        fa = _frac(res)
    net = dict(inp=(c, h, w), layers=net_layers)
    for s, (Wi, bi, _) in zip(model.shapes(net), params):
        assert Wi.shape == (s['cout'], s['cin'], s['k'], s['k']) and bi.shape == (s['cout'],), (Wi.shape, s)
    return net, params


def write(net, params, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    flash = model.flash_image(net, params)
    (out / 'flash.bin').write_bytes(flash)
    (out / 'layers.vh').write_text(model.layers_vh(net, len(flash)))
    return flash
