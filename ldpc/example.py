''' Пример кодирования с готовыми H и G. Через  #! отмечены необходимые шаги'''
from pathlib import Path

import numpy as np

import dwm
import ldpc



def main():
    root = Path(__file__).resolve().parents[1]
    params = dwm.Params()
    params.net_path = str(root / "dwm_networks.mat")
    encoder, decoder, mask, _ = dwm.load_nets(params)
    cover = dwm.read_image(str(root / "text.png"), "cover image", params.IMG_SIZE) #! пример с картинкой, на которой сейчас много ошибок

    k = 15*(2**4)-1 #! информационная длина (48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400, 416, 432, 448, 464, 480)
    rng = np.random.default_rng()
    message = rng.integers(0, 2, size=k, dtype=np.uint8)
    codeword = ldpc.encode(message, k=k) #! кодирование, из k бит получаются 512 бит; перед bits_to_message и embed
    watermark = dwm.bits_to_message(codeword, params.L)
    embedded, _ = dwm.embed(cover, watermark, encoder, mask, params, rng=rng)
    _, _, llr = dwm.extract(embedded, decoder, params, return_llr=True) #! нужен флаг return_llr=True и выход llr
    recovered = ldpc.decode(llr, k=k) #! декодировщик использует выход llr
    errors = np.count_nonzero(recovered != message)
    print(f"Доля ошибочных битов: {errors}/{message.size} = {errors / message.size:.2%}")


if __name__ == "__main__":
    main()
