# CSC592 - Topics in LLMs (Final Presentation)
## Extensions of SEAL: Addressing Catastrophic Forgetting in Sequential Learning Tasks

### Overview
This experiment follows up on observations and suggestions made by the authors of the SEAL paper that were, to the best of our knowledge, not actually carried out despite being mentioned in the paper. 

In Sequential learning tasks, a trained SEAL is repeatedly presented with new SQuaD passages. Using it's prior SEAL training, it generates self-edits for each passage _without_ additional instruction on how to generate effective self-edits. 

Those self-edits, along with the passage itself, are used to train low-rank adapters (LoRA) which are then naively merged into the main model. After each LoRA merge, the model is re-evaluated on each of the preceding passages and the corresponding knowledge incorporation task. The result is a lower triangular matrix the entries of which provide a numerical measure of performance post-merge, and show the degraded performance which eventually leads to catastrophic forgetting. The visualization recording the results of the naive LoRA experiments carried out by the SEAL authors is shown below: 

<img width="324" height="444" alt="image" src="https://github.com/user-attachments/assets/f0a3c68d-580a-419a-88f2-1a56057a2e3d" />

Our contribution is to implement a version of this experiment using _Orthogonal LoRA_, following up on a suggestion by SEAL authors themselves. _Orthogonal LoRA_ potentially address catastrophic forgetting by merging low-rank adapters into the main model only along directions in the main model's weight-space that are _orthogonal_ to those directions ocrresponding to prior edits. This is essentially a way of trying to avoid _overwriting_ prior edits by restricting future LoRA merges to use regions of weight-space not already "occupied" by prior edits. 

The hope is that merging adapters orthogonally will allow new knowledge incorporation without degrading prior knowledge. Our experiment attempts to test the viability of this suggestion by implementing a version of Orthogonal LoRA. 
### Running our experiment. 
---

Our experiment can be run on the UNITY high-performance computing cluster using the following steps: 

- Fork this repo, and copy it to your local.
  
  - use the BASH command provided in the setup instructions for SEAL, below, replacing their github repository's url with ours.
- Migrate the code to UNITY using scp. For example:
  
```bash
 scp -r ./SEAL brendon_lucas_uri_edu@unity:/work/pi_csc592_uri_edu/brendon_lucas_uri_edu/
```
- Follow the environment setup instructions provided by the SEAL team (below) to create their virtual environment.
  
    - It is recommended that you use `venv` here rather than `conda`.
    - Our `requirements.txt` has been confirmed to work on UNITY.

- On UNITY, `cd` to the directory `.../SEAL/general-knowledge/scripts/`. The shell script `run_continual.sh` executes __both__ of our experiments.

    - To run naive LoRA merge, use the command `sbatch run_continual.sh 0 false`
    - To run orthogonal LoRA merge, use the command `sbatch run_continual.sh 1 true`

- The default values in the shell script are enough for at least one sequential run (over all 8 SQuAD passages). More sweeps over the entire sequence (e.g., for computing means, variances, etc.) will require increasing the time-limit for each job, and will result in longer queue wait times.
  
    - NOTE: It is _highly_ recommended that you manually download the Qwen2.5-7B base model before running the above shell scripts. These jobs on UNITY tended to hang if a cached model was not used. 

- The jobs will output logs to `.../SEAL/logs`. Copy the logs to  `.../SEAL/general-knowledge/src/results_and_plotting/run_results` after at least one sweep over the SQuAD passages is completed, and change over to that directory.

- In the `run_results` directory, execute
  ```python
  python3 plot_comparison.py
  ```
- The script will parse the logs and will generate the comparison visualization as a png file in the same directory.

  
# Self-Adapting Language Models


[Paper](https://arxiv.org/abs/2506.10943), [Website](https://jyopari.github.io/posts/seal)

[Adam Zweiger](https://adamzweiger.github.io/),
[Jyothish Pari](https://jyopari.github.io),
[Han Guo](https://han-guo.info/),
[Ekin Akyürek](https://ekinakyurek.github.io/),
[Yoon Kim](https://people.csail.mit.edu/yoonkim/),
[Pulkit Agrawal](https://people.csail.mit.edu/pulkitag/)

MIT CSAIL

<img src="few-shot/assets/SEAL.png" alt="SEAL" width="400"/>

SEAL (**Se**lf-**A**dapting **L**LMs) is a framework for training language models via RL to generate self-edits (finetuning data and other update directives for themselves) in response to new inputs. 

We explore SEAL in two domains:
- [general-knowledge](general-knowledge): Incorporating new factual knowledge
- [few-shot](few-shot): Adapting to new tasks from few-shot examples

Both folders include code, data, and documentation.

## 🔧 Setup

### 1. Clone the repository

```bash
git clone https://github.com/Continual-Intelligence/SEAL.git
cd SEAL
```

### 2. Set up a virtual environment

Using **conda**:

```bash
conda create -n seal_env python=3.12
conda activate seal_env
```

Using **venv**:

```bash
python3.12 -m venv seal_env
source seal_env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

Create a `.env` file in the project root and add your OpenAI API key:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 5. SLURM users

Before running any shell scripts, make sure to update the SLURM directives at the top of each `.sh` file to match your system configuration. All experiments can be run with 2 A100/H100 GPUs. Other setups may require refactoring and/or changing model sizes.


## 📄 Citation

If you found this work useful, please cite:

```
@misc{zweiger2025selfadaptinglanguagemodels,
      title={Self-Adapting Language Models}, 
      author={Adam Zweiger and Jyothish Pari and Han Guo and Ekin Akyürek and Yoon Kim and Pulkit Agrawal},
      year={2025},
      eprint={2506.10943},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2506.10943}, 
}
```
