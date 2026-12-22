<p align="center"><img src="assets/banner.svg" alt="OllamaForge: a picture being printed in yellow, magenta, cyan and black" width="100%"></p>

Type what you want to see, and your own computer makes the picture. You watch it print, one ink at a time. No account and no upload: your words and your pictures stay on your computer.

<p align="center"><img src="assets/printing.jpg" alt="The app at step 15 of 20, with the lighthouse half printed" width="49%"> <img src="assets/printed.jpg" alt="The finished picture of a lighthouse above huge waves" width="49%"></p>

## Start it

You need Python 3.11 or newer. An NVIDIA card makes a picture in seconds; without one it works too, but takes minutes.

```bash
git clone https://github.com/rar-file/OllamaForge.git
cd OllamaForge
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python server.py
```

Then open **http://localhost:6010**. The first start downloads a model of about 2 GB.

**Windows with an NVIDIA card:** the normal `torch` download for Windows doesn't use the card. Before `pip install -r requirements.txt`, install the CUDA version with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

## What it can do

- **Watch it happen.** Yellow goes on first, then magenta, cyan and black, following the real steps of the model.
- **Line up more.** Press Print again while one is running, and the next ones wait their turn. You can stop any of them.
- **Keep everything.** Every picture is saved in the `history` folder with its words and settings.
- **Make it again.** Open an old picture and choose *Use these settings*. The same words, settings and seed give the same picture.

`Ctrl` + `Enter` prints. The arrow keys go through your prints, and `Escape` closes them.

## What makes the pictures

| | What you need | Good to know |
|---|---|---|
| **Built in** | nothing else | Five Stable Diffusion models, picked in the app |
| **Stable Diffusion WebUI** | [AUTOMATIC1111](https://github.com/AUTOMATIC1111/stable-diffusion-webui) running with `--api` on port 7860 | Uses your own models and samplers |
| **Ollama** | [Ollama](https://ollama.com/blog/image-generation) with an image model, on port 11434 | `x/z-image-turbo` or `x/flux2-klein` |

To add a built-in model, put its Hugging Face name in the `NATIVE_MODELS` list at the top of `server.py`. It has to be a Stable Diffusion 1.x model.

## Settings

```bash
python server.py --port 8080       # another port
python server.py --host 0.0.0.0    # let other devices on your network use it
```

Normally only your own computer can open OllamaForge. With `--host 0.0.0.0`, everyone on your network can use it and see your pictures.

## If something goes wrong

- **It's slow.** Run `python -c "import torch; print(torch.cuda.is_available())"`. If it says `False`, your graphics card isn't being used.
- **Out of memory.** Choose a smaller size.
- **WebUI or Ollama says "not running".** Start it first, then reload the page.

## License

[MIT](LICENSE). The lettering is [Archivo](https://github.com/Omnibus-Type/Archivo), under the [Open Font License](fonts/OFL.txt). Each model has its own license on Hugging Face.
