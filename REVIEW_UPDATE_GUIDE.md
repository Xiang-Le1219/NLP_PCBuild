# Complete requirement review update

Use the **Full Project** archive for a new repository, or the **Update Only**
archive to replace files in your existing GitHub repository.

Updated files: `app.py`, `catalog_nlu.py` and new `review_requirements.py`.
The update also includes regression tests and documentation.

1. Extract the ZIP. Upload its contents directly to the GitHub repository root.
2. Keep the original `adapters/`, `data/`, `csv/`, `results/`, notebook and Python modules.
3. Commit; let Streamlit redeploy (reboot if needed).
4. Test: `Gaming PC RM6000, RTX 4060, 32GB DDR5-6000 RAM, 1TB NVMe SSD, 750W gold PSU, white case, 27-inch 144Hz monitor, black wireless mouse, RGB keyboard, 1080p webcam.`
5. In **Review**, verify CPU/GPU, RAM, SSD, monitor, mouse, keyboard,
   PSU/case properties and webcam mention. Change or untick a detailed
   constraint and verify the final requirement summary in **Your build**.

The *full catalogue* supports browsing all 25 original categories; automatic
compatibility filtering covers the 11 cleaned core categories. Optional
accessory text snippets help users review their intentions but do not imply
unsupported compatibility checks.

Testing completed locally with Python syntax checks, 15 unit tests and 10
PC build smoke-test cases. GPU inference and hosted Streamlit rendering were
not executed in the local environment.
