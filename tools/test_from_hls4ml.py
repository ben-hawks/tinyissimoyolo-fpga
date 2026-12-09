"""Round trip: engine weights -> Keras model + hls4ml configuration -> hls4ml -> engine weights.

usage (needs hls4ml and Keras 3):  python tools/test_from_hls4ml.py [predict]
Checks that tools/from_hls4ml.py reproduces, byte for byte, the flash image of a small random
network and of the trained network in weights/. With `predict`, also compiles hls4ml's own
bit-accurate C++ model of the small network and compares its outputs with model.py.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np  # noqa: E402
import keras  # noqa: E402
import hls4ml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import model  # noqa: E402
from tools import from_hls4ml as conv  # noqa: E402


def to_hls4ml(net, params, fa, fw, out_dir):
    """The network as a Keras model with float weights, and hls4ml's graph for it."""
    L = keras.layers
    c, h, w = net['inp']
    ss = model.shapes(net)
    seq, cfg_types, flat = [keras.Input((h, w, c), name='image')], {}, False
    for n, (s, l) in enumerate(zip(ss, net['layers'])):
        if l['kind'] == 'conv':
            seq.append(L.Conv2D(s['cout'], 3, padding='same', name=f'l{n}'))
        else:
            if not flat:
                seq.append(L.Flatten(name='flatten'))
                flat = True
            seq.append(L.Dense(s['cout'], name=f'l{n}'))
        cfg_types[f'l{n}'] = {'weight': f'fixed<8,{8 - fw[n]}>', 'bias': f'fixed<32,{32 - fa[n] - fw[n]}>',
                              'accum': f'fixed<40,{40 - fa[n] - fw[n]}>'}
        if s['last']:
            cfg_types[f'l{n}']['result'] = f'fixed<8,{8 - fa[n + 1]},TRN,SAT>'
        else:
            cfg_types[f'l{n}']['result'] = f'fixed<40,{40 - fa[n] - fw[n]}>'
            seq.append(L.ReLU(name=f'relu{n}'))
            cfg_types[f'relu{n}'] = {'result': f'ufixed<8,{8 - fa[n + 1]},TRN,SAT>'}
        if s['pool']:
            seq.append(L.MaxPooling2D(2, name=f'pool{n}'))
            cfg_types[f'pool{n}'] = {'result': f'ufixed<8,{8 - fa[n + 1]},TRN,SAT>'}
    km = keras.Sequential(seq)
    first_dense = True
    for n, (s, l, (W, b, _)) in enumerate(zip(ss, net['layers'], params)):
        Wf = W.astype(np.float64) * 2.0 ** -fw[n]
        if l['kind'] == 'conv':
            Wk = Wf.transpose(2, 3, 1, 0)                              # [ky, kx, in, out]
        else:
            Wk = Wf[:, :, 0, 0]
            if first_dense:                                            # engine order [c, h, w] -> Keras [h, w, c]
                pc, ph, pw = prev
                Wk = Wk.reshape(-1, pc, ph, pw).transpose(0, 2, 3, 1).reshape(Wk.shape[0], -1)
                first_dense = False
            Wk = Wk.T
        km.get_layer(f'l{n}').set_weights([Wk, b.astype(np.float64) * 2.0 ** -(fa[n] + fw[n])])
        prev = (s['cout'], s['ho'], s['wo'])
    cfg = hls4ml.utils.config_from_keras_model(km, granularity='name', backend='Vivado')
    cfg['LayerName']['image']['Precision']['result'] = 'ufixed<8,0>'
    for name, types in cfg_types.items():
        cfg['LayerName'][name]['Precision'].update(types)
    hm = hls4ml.converters.convert_from_keras_model(km, hls_config=cfg, backend='Vivado', io_type='io_parallel', output_dir=str(out_dir))
    return hm


def scales_from_shifts(params, fw_all=7):
    fa, fw = [8], []
    for _, _, shift in params:
        fw.append(fw_all)
        fa.append(fa[-1] + fw_all - shift)
    return fa, fw


def check(name, net, params, fa, fw, out):
    hm = to_hls4ml(net, params, fa, fw, out / 'hls4ml')
    net2, params2 = conv.convert(hm)
    want, got = model.flash_image(net, params), conv.write(net2, params2, out)
    same = want == got and model.layers_vh(net, len(want)) == (out / 'layers.vh').read_text()
    print(f'{name}: {"PASS" if same else "FAIL"} flash image {len(got)} bytes, layer table {"same" if same else "differs"}')
    return same, hm


if __name__ == '__main__':
    out = ROOT / 'build' / 'from_hls4ml'
    ok = True
    net = model.NETS['tiny']
    image = np.random.default_rng(1000).integers(0, 256, net['inp'], dtype=np.int64)
    params = model.random_params(net, image, 0)
    fa, fw = scales_from_shifts(params)
    same, hm = check('tiny, random weights', net, params, fa, fw, out / 'tiny')
    ok &= same
    if 'predict' in sys.argv[1:]:
        rng = np.random.default_rng(5)
        images = rng.integers(0, 256, (64,) + net['inp'], dtype=np.int64)
        want = np.stack([model.forward(net, params, im).ravel() for im in images])
        hm.compile()
        y = hm.predict(np.ascontiguousarray(images.transpose(0, 2, 3, 1) / 256.0))
        got = np.round(np.asarray(y).reshape(len(images), -1) * 2.0 ** fa[-1]).astype(np.int64)
        bad = int((got != want).sum())
        print(f'tiny, hls4ml C++ model against model.py: {"PASS" if bad == 0 else "FAIL"} ({want.size - bad}/{want.size} outputs equal over {len(images)} images)')
        ok &= bad == 0
    # A network the engine cannot run must be refused, not converted.
    bad_model = keras.Sequential([keras.Input((8, 8, 3), name='image'), keras.layers.Conv2D(16, 3, strides=2, padding='same', name='l0')])
    cfg = hls4ml.utils.config_from_keras_model(bad_model, granularity='name', backend='Vivado')
    cfg['LayerName']['image']['Precision']['result'] = 'ufixed<8,0>'
    cfg['LayerName']['l0']['Precision']['weight'] = 'fixed<8,1>'
    try:
        conv.convert(hls4ml.converters.convert_from_keras_model(bad_model, hls_config=cfg, backend='Vivado', output_dir=str(out / 'bad')))
        print('stride-2 convolution: FAIL (accepted)'); ok = False
    except conv.Unsupported as e:
        print(f'stride-2 convolution: PASS (refused: {e})')
    stem = ROOT / 'weights' / 'tinyissimo_voc3'
    if stem.with_suffix('.bin').exists():
        net = model.NETS['tinyissimo']
        params = model.parse_flash(net, stem.with_suffix('.bin').read_bytes())
        q = json.loads(stem.with_suffix('.json').read_text())['scales']
        same, _ = check('tinyissimo, trained weights', net, params, q['fa'], q['fw'], out / 'tinyissimo')
        ok &= same
    sys.exit(0 if ok else 1)
