import warnings
warnings.filterwarnings("ignore")

from jobchain import llm, run_chain, COMPANY, JOB_DESCRIPTION, RESUME

def single_prompt(company, job_description, resume):
    prompt = (
        f"Write a cover letter to {company} for this job, based on my resume.\n\n"
        f"JOB:\n{job_description}\n\nRESUME:\n{resume}"
    )
    return llm(prompt)

print("=" * 20, "SINGLE PROMPT", "=" * 20)
print(single_prompt(COMPANY, JOB_DESCRIPTION, RESUME))

print("\n" + "=" * 20, "CHAIN", "=" * 20)
print(run_chain(COMPANY, JOB_DESCRIPTION, RESUME))