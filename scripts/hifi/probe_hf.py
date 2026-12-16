from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
for repo in ["Ruicheng/moge-2-vitl-normal", "Ruicheng/moge-2-vitl", "Ruicheng/moge-2-vitb-normal", "Ruicheng/moge-3-vitl", "Insta360-Research/DAP-weights"]:
    try:
        files = [(f.rfilename, getattr(f, "size", None)) for f in api.model_info(repo, files_metadata=True).siblings]
        print(repo, files)
    except Exception as e:
        print(repo, "ERR", type(e).__name__, str(e)[:200])
for repo, fname in [("Ruicheng/moge-2-vitl-normal", "model.pt"), ("Ruicheng/moge-2-vitb-normal", "model.pt")]:
    try:
        print("download", repo, hf_hub_download(repo, fname))
    except Exception as e:
        print("download failed", repo, type(e).__name__, str(e)[:300])
