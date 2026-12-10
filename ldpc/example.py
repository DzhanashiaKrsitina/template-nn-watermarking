from pathlib import Path

import numpy as np

import dwm
import ldpc



def main():
    root = Path(__file__).resolve().parents[1]
    params = dwm.Params()
    params.net_path = str(root / "dwm_networks.mat")
    encoder, decoder, mask, _ = dwm.load_nets(params)
    cover = dwm.read_image(str(root / "sample.jpg"), "cover image", params.IMG_SIZE)

    k = 256
    rng = np.random.default_rng()
    message = rng.integers(0, 2, size=k, dtype=np.uint8)
    codeword = ldpc.encode(message, k=k)
    watermark = dwm.bits_to_message(codeword, params.L)
    embedded, _ = dwm.embed(cover, watermark, encoder, mask, params, rng=rng)
    _, _, llr = dwm.extract(embedded, decoder, params, return_llr=True)
    recovered = ldpc.decode(llr, k=k)
    errors = np.count_nonzero(recovered != message)
    print(f"Доля ошибочных битов: {errors}/{message.size} = {errors / message.size:.2%}")


if __name__ == "__main__":
    main()
