"""Строчки, необходимые для кодирования, отмечены восклицательными знаками """
# Информационные последовательности из 256 бит кодируются в 512 бит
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

    rng = np.random.default_rng()
    message = rng.integers(0, 2, size=256, dtype=np.uint8)
    codeword = ldpc.encode(message) # ! кодирование перед bits_to_message и embed
    watermark = dwm.bits_to_message(codeword, params.L)
    embedded, _ = dwm.embed(cover, watermark, encoder, mask, params, rng=rng)
    # прохождение изображения по каналу
    _, _, llr = dwm.extract(embedded, decoder, params, return_llr=True) # ! при извлечении нужно return_llr=True и выход llr
    recovered = ldpc.decode(llr) # ! декодирование из llr
    errors = np.count_nonzero(recovered != message)
    print(f"Message BER: {errors}/{message.size} = {errors / message.size:.2%}")


if __name__ == "__main__":
    main()
