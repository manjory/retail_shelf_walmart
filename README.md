## FLOW
Client (browser / curl)
  -> POST /api/caption (image)
    -> Flask server (src.app)
      -> tries: Learned model (models/model.pt) -> Encoder + Decoder
         else: HeuristicCaptioner (torchvision Faster R-CNN)
      -> Postprocess: apply retail rules, cap to 12 words
    -> Response JSON { caption, meta }


## Clone this repo

## Run the following cert for MacOs steps you listed if you encounter cert issues:
sudo xcodebuild -license accept
/Applications/Python\ 3.12/Install\ Certificates.command  # if present
pip install --upgrade certifi
brew install ca-certificates
conda install -c conda-forge ca-certificates
conda update -c conda-forge ca-certificates
