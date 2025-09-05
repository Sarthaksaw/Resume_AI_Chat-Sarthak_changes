# main.py

import asyncio
import logging

# Configure logging for the application
# logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

# Import the graph builder functions (use absolute import so script can be run directly)
from graph_builder import build_resume_graph, run_interactive_session
from agents.resume_builder_state import ResumeBuilderState

async def main():
    """Main function to build and run the resume builder graph."""
    # Pre-populate initial state with provided resume + JD info
    initial_state = ResumeBuilderState()
    # Raw resume sections content (example / placeholder strings)
    initial_state.resume_sections = {
        "skills": ["java", "python", "aws", "docker", "kubernetes"],
        "experiences": "Senior Developer at XYZ Corp building data pipelines and APIs. Led a team of 5 developers.",
        "education": "B.Tech Computer Science, ABC University, 2022. GPA: 3.8/4.0",
        "projects": [
            "Real-time analytics platform (Python, Kafka, Redis)",
            "Resume intelligence tool (LLM, embeddings, vector DB)",
        ],
        "summary": "Results-driven software engineer with 5+ years of experience in building scalable applications. Specialized in Python, cloud technologies, and system design.",
        "contact": {
            "email": "john.doe@example.com",
            "phone": "+1 (555) 123-4567",
            "linkedin": "linkedin.com/in/johndoe",
            "github": "github.com/johndoe"
        },
        "certificates": [
            "AWS Certified Solutions Architect - Associate (2023)",
            "Google Cloud Professional Data Engineer (2022)",
            "Docker Certified Associate (2021)"
        ],
        "publications": [
            "Optimizing Microservices Communication: A Case Study (2023)",
            "Machine Learning Model Deployment Best Practices (2022)"
        ],
        "languages": [
            {"name": "English", "proficiency": "Native"},
            {"name": "Spanish", "proficiency": "Professional Working"},
            {"name": "Hindi", "proficiency": "Native"}
        ],
        "recommendations": [
            {
                "name": "Jane Smith",
                "position": "CTO at XYZ Corp",
                "text": "John consistently delivered high-quality code and mentored junior team members.",
                "date": "2024-01-15"
            },
            {
                "name": "Mike Johnson",
                "position": "Senior Developer at ABC Tech",
                "text": "Exceptional problem-solving skills and a great team player.",
                "date": "2023-11-05"
            }
        ],
        "custom": {
            "achievements": [
                "Speaker at TechConf 2023: 'Modern Cloud Architectures'",
                "Open Source Contributor: Contributed to 5+ major projects"
            ],
            "volunteer": [
                "Mentor at Code for Good (2022-Present)",
                "Organizer at Local Hackathon (2021, 2022)"
            ]
        }
    }
    initial_state.jd_summary = (
        "JD Summary: Looking for a Python developer proficient in data analysis, APIs, cloud (AWS/GCP), "
        "and modern tooling (Docker, CI/CD). Bonus for NLP and vector database experience."
    )
    initial_state.section_objects = {
        "skills": {
            "section_name": "skills",
            "alignment_score": 85,
            "missing_requirements": ["GCP", "Terraform"],
            "recommended_question": "Do you have infrastructure as code experience?",
        },
        "experiences": {
            "section_name": "experiences",
            "alignment_score": 78,
            "missing_requirements": ["quantified impact"],
            "recommended_question": "Can you add metrics to achievements?",
        },
        "education": {
            "section_name": "education",
            "alignment_score": 90,
            "missing_requirements": [],
            "recommended_question": None,
        },
        "projects": {
            "section_name": "projects",
            "alignment_score": 75,
            "missing_requirements": ["performance metrics", "user impact"],
            "recommended_question": "What was the user impact of these projects?",
        },
        "summary": {
            "section_name": "summary",
            "alignment_score": 70,
            "missing_requirements": ["specific achievements", "technologies used"],
            "recommended_question": "Can you highlight specific achievements?",
        },
        "contact": {
            "section_name": "contact",
            "alignment_score": 95,
            "missing_requirements": [],
            "recommended_question": None,
        },
        "certificates": {
            "section_name": "certificates",
            "alignment_score": 80,
            "missing_requirements": ["recent cloud certifications"],
            "recommended_question": "Have you considered getting certified in Azure?",
        },
        "publications": {
            "section_name": "publications",
            "alignment_score": 60,
            "missing_requirements": ["citations", "conference details"],
            "recommended_question": "Can you add citation counts?",
        },
        "languages": {
            "section_name": "languages",
            "alignment_score": 100,
            "missing_requirements": [],
            "recommended_question": None,
        },
        "recommendations": {
            "section_name": "recommendations",
            "alignment_score": 65,
            "missing_requirements": ["diverse recommenders", "specific skills mentioned"],
            "recommended_question": "Can you get a recommendation from a technical lead?",
        },
        "custom": {
            "section_name": "custom",
            "alignment_score": 50,
            "missing_requirements": ["professional development", "community involvement details"],
            "recommended_question": "Would you like to add any professional development activities?",
        }
    }

    compiled_graph = build_resume_graph(initial_state=initial_state)

    # Run the interactive session
    await run_interactive_session(compiled_graph)

if __name__ == "__main__":
    asyncio.run(main())
