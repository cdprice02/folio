# Data and weights live in Git LFS

Source downloads, the cleaned splits and the final weights of recorded runs are
committed with Git LFS, so one commit pins code, data and weights together.
Intermediate checkpoints stay out. DVC adds a second tool and storage to set up,
and the Hugging Face Hub pins data and code separately; neither is justified at
this size.

## Consequences

- GitHub meters LFS storage and bandwidth, and clones of this public repository
  count against the owner's bandwidth.
- Deleting a file does not free its LFS storage, so additions are deliberate.
- CI does not fetch LFS files; tests use small fixtures.
- Sharing the model publicly may justify the Hugging Face Hub later.
