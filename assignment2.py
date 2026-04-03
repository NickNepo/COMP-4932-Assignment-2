import numpy as np
import matplotlib.pyplot as plt

def decode_jpeg():
    # --- Input Data ---
    dc_val = -26
    rlc_input = [(0, -3), (1, -3), (0, -2), (0, -6), (0, 2), (0, -4), (0, 1), (0, -3), 
                 (0, 1), (0, 1), (0, 5), (0, 1), (0, 2), (0, -1), (0, 2), (5, -1), 
                 (0, -1), (0, 0)]

    # --- Step 1: Decode the 64-vector ---
    vector = [dc_val]
    for run, val in rlc_input:
        if (run, val) == (0, 0): # EOB
            break
        for _ in range(run):
            vector.append(0)
        vector.append(val)
    
    # Pad to 64
    vector = vector + [0] * (64 - len(vector))

    # --- Step 2: Reconstruct 8x8 block using Standard Zig-Zag scan ---
    # This specific order is required to map the 1D vector to the 2D DCT grid
    zigzag_map = [
        0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    ]
    
    dct_block = np.zeros(64)
    for i in range(64):
        dct_block[zigzag_map[i]] = vector[i]
    dct_coeffs = dct_block.reshape((8, 8))

    # --- Step 3: Multiply by Luminance Quantization Table ---
    q_table = np.array([
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99]
    ])
    F_uv = dct_coeffs * q_table

    # --- Step 4: 2D Inverse DCT (IDCT) using the exact formula ---
    reconstructed = np.zeros((8, 8))
    
    # C(u) function
    def C(w):
        return 1/np.sqrt(2) if w == 0 else 1.0

    for i in range(8):
        for j in range(8):
            sum_val = 0
            for u in range(8):
                for v in range(8):
                    # Using the formula: (C(u)C(v)/4) * cos * cos * F(u,v)
                    term = (C(u) * C(v) / 4.0) * \
                           np.cos(((2*i + 1) * u * np.pi) / 16.0) * \
                           np.cos(((2*j + 1) * v * np.pi) / 16.0) * \
                           F_uv[u, v]
                    sum_val += term
            reconstructed[i, j] = sum_val

    print("Step 4 Checkpoint Matrix (f_tilde):")
    checkpoint_matrix = np.round(reconstructed).astype(int)
    print(checkpoint_matrix)

    # --- Step 5: Level Shift (Add 128) ---
    decoded_image = np.round(reconstructed + 128).astype(int)
    decoded_image = np.clip(decoded_image, 0, 255)

    # --- Comparison Data ---
    original_image = np.array([
        [52, 55, 61, 66, 70, 61, 64, 73],
        [63, 59, 55, 90, 109, 85, 69, 72],
        [62, 59, 68, 113, 144, 104, 66, 73],
        [63, 58, 71, 122, 154, 106, 70, 69],
        [67, 61, 68, 104, 126, 88, 68, 70],
        [79, 65, 60, 70, 77, 68, 58, 75],
        [85, 71, 64, 59, 55, 61, 65, 83],
        [87, 79, 69, 68, 65, 76, 78, 94]
    ])

    # Display images
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(decoded_image, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title("Decoded 8x8 Image")
    axes[1].imshow(original_image, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title("Original 8x8 Image")
    plt.show()

    return decoded_image

if __name__ == "__main__":
    decode_jpeg()