# WIDER FACE Validation Subset Source

- **Dataset Name:** WIDER FACE (A Face Detection Benchmark)
- **Authors:** Shuo Yang, Ping Luo, Chen Change Loy, and Xiaoou Tang (CVPR 2016)
- **Official Homepage:** http://shuoyang1213.me/WIDERFACE/
- **Validation Archive Mirror (linked from official page):** https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_val.zip
- **Annotations Archive:** http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip
- **Subset Selection Protocol:** 200 deterministic validation images selected via `src/download_assets.py` (seed `40495`, event-stratified round-robin across validation categories with `1 <= valid_faces <= 40`), partitioned into 50 threshold-tuning images and 150 held-out test images (`selected_200.json`).
