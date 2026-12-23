# MLOps Practical 1 – Version Control with Git

## Overview

This repository is created as part of **Practical 1 of the Machine Learning Operations (MLOps) course** at Nirma University.

The practical demonstrates the fundamentals of version control using Git and GitHub, including repository creation, tracking changes, managing branches, and collaborating with another developer through pull requests and merging.

A Bengaluru House Prices dataset is included along with a Python script to establish a basic dataset-processing project structure.

## Objectives

- Understand the fundamentals of Git and distributed version control.
- Create and manage a GitHub repository.
- Track project files and changes using Git.
- Implement branching and merging for collaborative development.
- Collaborate with a project partner using GitHub.
- Understand the pull request workflow for integrating contributions.

## Repository Structure

```text
mlops_repo1/
│
├── bengaluru_house_prices.csv
├── bengaluru_house_price.py
├── LICENSE
└── README.md
```

| File | Description |
|---|---|
| `bengaluru_house_prices.csv` | Dataset containing Bengaluru house price information. |
| `bengaluru_house_price.py` | Python script associated with the dataset. |
| `LICENSE` | MIT License information. |
| `README.md` | Repository documentation. |

## Technologies and Tools

- **Git:** Distributed version control system.
- **GitHub:** Cloud-based repository hosting and collaboration platform.
- **Python:** Programming language used for the dataset-related script.
- **Visual Studio Code:** Development environment.
- **CSV:** Dataset storage format.

## Git Workflow Implemented

The following Git operations were performed during this practical:

1. Repository creation on GitHub.
2. Cloning the repository to the local development environment.
3. Configuring and checking repository branches.
4. Adding project files using `git add`.
5. Creating commits with descriptive commit messages.
6. Creating an individual branch for collaborative development.
7. Pushing the branch to the remote GitHub repository.
8. Creating and accepting a Pull Request.
9. Merging the contribution into the main branch.
10. Verifying the final repository status and commit history.

### Important Git Commands

```bash
# Clone repository
git clone <repository-url>

# Check repository status
git status

# View available branches
git branch

# Create and switch to a new branch
git checkout -b <branch-name>

# Stage changes
git add .

# Commit changes
git commit -m "Descriptive commit message"

# Push branch to GitHub
git push origin <branch-name>

# Switch to main branch
git checkout main

# Merge another branch
git merge <branch-name>

# Synchronize with remote repository
git pull origin main

# View commit history
git log --oneline
```

## Collaborative Development

This practical was performed collaboratively using a shared GitHub repository.

- **Repository Owner:** AYUSH-SIGMA365
- **Collaborator:** AADIT213
- **Main Branch:** `main`
- **Contributor Branch:** `aadit`

The collaborator created a separate branch named `aadit`, added the Bengaluru house prices dataset, committed the changes, and pushed the branch to GitHub.

A Pull Request was subsequently created and merged into the `main` branch, demonstrating the collaborative version control workflow.

## Learning Outcomes

Through this practical, the following concepts were demonstrated:

- Understanding local and remote repositories.
- Tracking and managing changes using Git.
- Working with multiple branches.
- Pushing and pulling changes between local and remote repositories.
- Understanding Pull Requests and collaborative code integration.
- Maintaining a shared project repository using GitHub.

## Conclusion

This practical provided hands-on experience with Git and GitHub as essential tools in the MLOps development lifecycle. It demonstrated how version control helps developers maintain project history, organize changes, work independently on separate branches, and integrate contributions through a structured collaboration workflow.
