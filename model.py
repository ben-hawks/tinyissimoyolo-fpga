"""Integer golden model of the accelerator, flash image writer and RTL layer table.

Definition of correct for rtl/yolo_core.v:
  feature maps are unsigned 8-bit, stored as [channel][row][column]
  weights signed 8-bit, biases signed 32-bit, one right shift per layer
  acc = sum(x * w) + bias            (3x3 with zero padding 1, or 1x1 for dense layers)
  y   = clamp(acc >> shift, 0, 255)  (ReLU and saturation); last layer: clamp to -128..127
  then 2x2 max pooling, stride 2, odd rows and columns dropped, where the layer has pooling
Flash image, in order: per layer one shift byte, then per group of P output channels the weights
(tap-major: for each tap (ic, ky, kx), P bytes) followed by P biases (4 bytes each, little endian).

usage: python model.py <net> [out_dir]   ->  layers.vh, flash.hex, flash.bin, image.hex, expect.hex
"""
import sys
from pathlib import Path

import numpy as np

P = 16   # output channels computed in parallel; every layer's output count must be a multiple


def conv(cout, pool=True):
    return dict(kind='conv', cout=cout, pool=pool)


def fc(cout):
    return dict(kind='fc', cout=cout)


# The network the accelerator runs: Ben's choice on 2026-12-11, run R9 (51.0% quantized, 233 ms
# per frame simulated). Its weights are weights/<ACCEL_NET>_voc3.*. The other entries are the
# paper reconstruction ('tinyissimo', R4) and studies.
ACCEL_NET = 'tinyissimo_deep4'

NETS = {
    # TinyissimoYOLO as reconstructed in PLAN.md, three-class head: 4x4 grid x (5 + 3). The
    # accelerator's network until 2026-12-11 (run R4); kept as the paper reconstruction.
    'tinyissimo': dict(inp=(3, 88, 88), layers=[conv(16), conv(32), conv(64), conv(128), conv(128), fc(256), fc(128)]),
    # The same layers on a 112x112 image: 3x3 final map, fc1 has 1,152 inputs. A sizing study.
    'tinyissimo112': dict(inp=(3, 112, 112), layers=[conv(16), conv(32), conv(64), conv(128), conv(128), fc(256), fc(128)]),
    # Capacity study (run R7): a second 3x3 convolution, without pooling, before the pools of
    # stages 3, 4 and 5. Same input, widths, head and output format as 'tinyissimo'.
    'tinyissimo_deep': dict(inp=(3, 88, 88), layers=[conv(16), conv(32), conv(64, pool=False), conv(64),
                                                     conv(128, pool=False), conv(128), conv(128, pool=False), conv(128),
                                                     fc(256), fc(128)]),
    # Run R8: three 3x3 convolutions (the last one pooling) in each of the 22x22, 11x11 and 5x5
    # stages; 11 convolutions. Sized for the engine with quad flash and overlapped weight loading.
    'tinyissimo_deep3': dict(inp=(3, 88, 88), layers=[conv(16), conv(32),
                                                      conv(64, pool=False), conv(64, pool=False), conv(64),
                                                      conv(128, pool=False), conv(128, pool=False), conv(128),
                                                      conv(128, pool=False), conv(128, pool=False), conv(128),
                                                      fc(256), fc(128)]),
    # Run R9: as tinyissimo_deep3 with a fourth 3x3 convolution in each of the 22x22, 11x11 and
    # 5x5 stages; 14 convolutions.
    'tinyissimo_deep4': dict(inp=(3, 88, 88), layers=[conv(16), conv(32),
                                                      conv(64, pool=False), conv(64, pool=False), conv(64, pool=False), conv(64),
                                                      conv(128, pool=False), conv(128, pool=False), conv(128, pool=False), conv(128),
                                                      conv(128, pool=False), conv(128, pool=False), conv(128, pool=False), conv(128),
                                                      fc(256), fc(128)]),
    # Small networks for fast simulation.
    'tiny': dict(inp=(3, 8, 8), layers=[conv(16), conv(32), fc(32), fc(16)]),
    'odd': dict(inp=(3, 11, 9), layers=[conv(16), conv(16, pool=False), conv(32), fc(16)]),
}


def shapes(net):
    """Per layer: cin, cout, h, w (input), k, pool, last, and derived sizes."""
    c, h, w = net['inp']
    out = []
    for i, l in enumerate(net['layers']):
        if l['kind'] == 'fc':
            c, h, w = c * h * w, 1, 1
        k = 3 if l['kind'] == 'conv' else 1
        pool = bool(l.get('pool')) and l['kind'] == 'conv'
        ho, wo = (h // 2, w // 2) if pool else (h, w)
        assert l['cout'] % P == 0 and ho > 0 and wo > 0
        out.append(dict(cin=c, cout=l['cout'], h=h, w=w, k=k, pool=pool, last=i == len(net['layers']) - 1,
                        hw=h * w, nt=k * k * c, ho=ho, wo=wo, howo=ho * wo))
        c, h, w = l['cout'], ho, wo
    return out


def layer_forward(s, x, W, b, shift):
    """x: uint8 [cin, h, w]. W: int [cout, cin, k, k]. Returns uint8 (int8 for the last layer)."""
    x = x.reshape(s['cin'], s['h'], s['w']).astype(np.int64)
    pad = s['k'] // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    acc = np.zeros((s['cout'], s['h'], s['w']), np.int64)
    for ky in range(s['k']):
        for kx in range(s['k']):
            acc += np.einsum('oi,ihw->ohw', W[:, :, ky, kx], xp[:, ky:ky + s['h'], kx:kx + s['w']])
    acc += b[:, None, None]
    assert np.abs(acc).max() < 2 ** 31
    v = acc >> shift
    v = np.clip(v, -128, 127) if s['last'] else np.clip(v, 0, 255)
    if s['pool']:
        v = v[:, :s['ho'] * 2, :s['wo'] * 2].reshape(s['cout'], s['ho'], 2, s['wo'], 2).max(axis=(2, 4))
    return v


def forward(net, params, image):
    x = image
    for s, (W, b, shift) in zip(shapes(net), params):
        x = layer_forward(s, x, W, b, shift)
    return x


def random_params(net, image, seed=0):
    """Random weights with each layer's shift calibrated so its outputs use the 8-bit range."""
    rng = np.random.default_rng(seed)
    params, x = [], image
    for s in shapes(net):
        W = rng.integers(-127, 128, (s['cout'], s['cin'], s['k'], s['k']))
        b = rng.integers(-2000, 2001, s['cout'])
        acc_peak = np.abs(layer_forward(dict(s, last=True, pool=False), x, W, b, 0).astype(np.int64)).max()
        shift = 0
        while shift < 31:   # smallest shift that leaves about 1% of outputs saturated
            y = layer_forward(dict(s, pool=False), x, W, b, shift)
            if np.mean((y == 255) | (y == 127) | (y == -128)) <= 0.01:
                break
            shift += 1
        params.append((W, b, shift))
        x = layer_forward(s, x, W, b, shift)
    return params


def flash_image(net, params):
    out = bytearray()
    for s, (W, b, shift) in zip(shapes(net), params):
        out.append(shift)
        taps = W.reshape(s['cout'], s['nt'])            # tap index = (ic * k + ky) * k + kx
        for g in range(0, s['cout'], P):
            out += taps[g:g + P].T.astype(np.int8).tobytes()
            out += b[g:g + P].astype('<i4').tobytes()
    return bytes(out)


def parse_flash(net, data):
    """Inverse of flash_image: the list of (W, b, shift) held in a flash image."""
    params, pos = [], 0
    for s in shapes(net):
        shift, pos = data[pos], pos + 1
        taps, bias = [], []
        for g in range(0, s['cout'], P):
            n = s['nt'] * P
            taps.append(np.frombuffer(data, np.int8, n, pos).reshape(s['nt'], P).T); pos += n
            bias.append(np.frombuffer(data, '<i4', P, pos)); pos += 4 * P
        W = np.concatenate(taps).astype(np.int64).reshape(s['cout'], s['cin'], s['k'], s['k'])
        params.append((W, np.concatenate(bias).astype(np.int64), shift))
    assert pos == len(data)
    return params


def layers_vh(net, flash_len):
    ss = shapes(net)
    # Buffer A holds the image and the outputs of odd layers, buffer B the outputs of even layers.
    a_bytes = max([ss[0]['cin'] * ss[0]['hw']] + [s['cout'] * s['howo'] for s in ss[1::2]])
    b_bytes = max(s['cout'] * s['howo'] for s in ss[0::2])
    fields = ['cin', 'cout', 'h', 'w', 'k', 'pool', 'last', 'hw', 'nt', 'ho', 'wo', 'howo']
    lines = ['// Generated by model.py. Do not edit.',
             f'localparam NL = {len(ss)};', f'localparam [23:0] TOTAL_LEN = 24\'d{flash_len};',
             f'localparam RESULT_IN_B = {len(ss) % 2};',
             f'localparam BUF_A_BYTES = {a_bytes};', f'localparam BUF_B_BYTES = {b_bytes};',
             f'localparam BUF_AW = {max((max(a_bytes, b_bytes) - 1).bit_length(), 1)};',
             f'localparam FILT_TAPS = {max(s["nt"] for s in ss)};', f'localparam RESULT_LEN = {ss[-1]["cout"] * ss[-1]["howo"]};']
    for f in fields:
        lines.append(f'function [15:0] L_{f.upper()}(input [3:0] l); case (l)')
        lines += [f'    {i}: L_{f.upper()} = {int(s[f])};' for i, s in enumerate(ss)]
        lines += [f'    default: L_{f.upper()} = 0;', 'endcase endfunction']
    return '\n'.join(lines) + '\n'


def write_trained(stem, index, out_dir, name='tinyissimo'):
    """Simulation files for exported network `name`: <stem>.bin and vector `index` of <stem>_vectors.npz.

    The expected output is the one stored at export, so this checks the RTL against the exported
    file and not against a second run of this module."""
    vec = np.load(f'{stem}_vectors.npz')
    return write(name, out_dir, flash=Path(f'{stem}.bin').read_bytes(),
                 image=vec['image'][index].astype(np.int64), result=vec['expect'][index])


def write(name, out_dir, seed=0, flash=None, image=None, result=None):
    net = NETS[name]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if flash is None:
        image = np.random.default_rng(seed + 1000).integers(0, 256, net['inp'], dtype=np.int64)
        params = random_params(net, image, seed)
        result = forward(net, params, image)
        flash = flash_image(net, params)
        shifts = [p[2] for p in params]
    else:
        shifts = None
    hexs = lambda data: '\n'.join(f'{int(v) & 255:02x}' for v in data) + '\n'
    (out_dir / 'layers.vh').write_text(layers_vh(net, len(flash)))
    (out_dir / 'flash.bin').write_bytes(flash)
    (out_dir / 'flash.hex').write_text(hexs(flash))
    (out_dir / 'image.hex').write_text(hexs(image.ravel()))
    (out_dir / 'expect.hex').write_text(hexs(result.ravel()))
    ss = shapes(net)
    return dict(flash_bytes=len(flash), params=sum(s['nt'] * s['cout'] + s['cout'] for s in ss),
                macs=sum(s['nt'] * s['cout'] * s['hw'] for s in ss), shifts=shifts,
                buf_aw=(max(max(s['cin'] * s['hw'], s['cout'] * s['howo']) for s in ss) - 1).bit_length(),
                image_bytes=image.size, result_bytes=result.size,
                max_map=max(max(s['cin'] * s['hw'], s['cout'] * s['howo']) for s in ss), max_taps=max(s['nt'] for s in ss))


if __name__ == '__main__':
    name = sys.argv[1]
    print(write(name, sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent / 'sim' / 'out' / name))
