# Interactive PPO Training Dashboard — Prototype

Files included:
- `app.py` — Streamlit prototype UI. Light-weight mock/demo built-in. Intended to be run inside Google Colab.
- `Interactive_PPO_Dashboard_Colab.ipynb` — Colab notebook to install dependencies, mount Drive, expose Streamlit via pyngrok, and run a sample SB3 PPO training run.
- `README.md` — this file.

## How to use (quick)
1. Open `Interactive_PPO_Dashboard_Colab.ipynb` in Google Colab.
2. Run the first cell to install dependencies.
3. Mount Google Drive if you want to save exports there.
4. Upload `app.py` to Colab (or copy from Drive) and run the Streamlit cell. Use pyngrok or other tunnel to access the Streamlit app URL.
5. In the Streamlit UI you can use **Demo** mode to test quickly, or upload your Gym-compatible env for **Real training**. Real training requires running SB3 in Colab (use the example code cell in the notebook).

## Notes
- Pause/Resume for real SB3 training should be implemented by checkpointing with `model.save()` and reloading the model to continue training.
- The Streamlit app provided here is a prototype UI; it includes a mock training loop for demonstration. The Colab notebook contains a runnable example of SB3 PPO training.
