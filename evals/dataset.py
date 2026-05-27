from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    domain: str
    cv_text: str
    must_match_keywords: set[str]


CASES: list[EvalCase] = [
    EvalCase(
        "ml-python",
        "ML engineer with 4 years Python, PyTorch, scikit-learn, transformers, MLOps, SageMaker.",
        {"python", "pytorch", "machine learning", "ml", "tensorflow"},
    ),
    EvalCase(
        "ml-python",
        "Senior researcher in NLP, fine-tuning LLMs, Python, HuggingFace, deep learning.",
        {"nlp", "llm", "huggingface", "python", "deep learning"},
    ),
    EvalCase(
        "ml-python",
        "Computer vision engineer, OpenCV, PyTorch, object detection, YOLO, real-time inference.",
        {"computer vision", "opencv", "pytorch", "vision", "detection"},
    ),
    EvalCase(
        "ml-python",
        "Recommender systems engineer, collaborative filtering, embeddings, Python, Spark.",
        {"recommend", "python", "spark", "embedding", "ml"},
    ),
    EvalCase(
        "data-engineer",
        "Data engineer with Airflow, dbt, Snowflake, Python, SQL, AWS, batch ETL pipelines.",
        {"airflow", "dbt", "snowflake", "etl", "sql", "data engineer"},
    ),
    EvalCase(
        "data-engineer",
        "Streaming data platform engineer, Kafka, Flink, Java, Scala, Kubernetes.",
        {"kafka", "flink", "streaming", "scala", "kubernetes"},
    ),
    EvalCase(
        "data-engineer",
        "Analytics engineer, dbt, BigQuery, SQL, looker, modeling.",
        {"dbt", "sql", "bigquery", "analytics", "looker"},
    ),
    EvalCase(
        "frontend-react",
        "Frontend engineer, React, TypeScript, Next.js, TailwindCSS, accessibility.",
        {"react", "typescript", "frontend", "next.js", "tailwind"},
    ),
    EvalCase(
        "frontend-react",
        "Senior React developer, Redux, GraphQL, performance optimization, web vitals.",
        {"react", "redux", "graphql", "frontend", "javascript"},
    ),
    EvalCase(
        "frontend-react",
        "UI engineer, design systems, Storybook, React, TypeScript, CSS-in-JS.",
        {"react", "typescript", "ui", "frontend", "design system"},
    ),
    EvalCase(
        "backend-go",
        "Backend engineer with Go, gRPC, Postgres, Kubernetes, microservices.",
        {"go", "golang", "grpc", "backend", "microservice"},
    ),
    EvalCase(
        "backend-go",
        "Distributed systems engineer in Go, Kafka, etcd, Raft consensus.",
        {"go", "golang", "distributed", "kafka", "backend"},
    ),
    EvalCase(
        "backend-go",
        "API platform engineer, Go, REST, OpenAPI, Postgres, Redis.",
        {"go", "golang", "api", "rest", "postgres"},
    ),
    EvalCase(
        "devops",
        "DevOps engineer, Terraform, AWS, Kubernetes, Helm, CI/CD with GitHub Actions.",
        {"terraform", "aws", "kubernetes", "devops", "ci/cd"},
    ),
    EvalCase(
        "devops",
        "SRE with Prometheus, Grafana, Kubernetes, on-call, incident response, Linux.",
        {"sre", "prometheus", "grafana", "kubernetes", "linux"},
    ),
    EvalCase(
        "devops",
        "Platform engineer, GCP, Pulumi, ArgoCD, Kubernetes, Docker.",
        {"gcp", "kubernetes", "docker", "platform", "devops"},
    ),
    EvalCase(
        "mobile-ios",
        "iOS engineer, Swift, SwiftUI, Combine, Core Data, App Store deployment.",
        {"ios", "swift", "swiftui", "mobile", "xcode"},
    ),
    EvalCase(
        "mobile-ios",
        "Mobile engineer with Swift, Objective-C, push notifications, mobile CI.",
        {"ios", "swift", "mobile", "objective-c", "xcode"},
    ),
    EvalCase(
        "mobile-ios",
        "Senior iOS developer, ARKit, Metal, performance tuning, Swift packages.",
        {"ios", "swift", "arkit", "mobile", "metal"},
    ),
    EvalCase(
        "security",
        "Security engineer, application security, OWASP, threat modeling, Python, SAST.",
        {"security", "owasp", "appsec", "threat", "vulnerab"},
    ),
    EvalCase(
        "security",
        "Cloud security engineer, AWS, IAM, GuardDuty, Terraform, compliance.",
        {"security", "aws", "iam", "cloud", "compliance"},
    ),
    EvalCase(
        "security",
        "Penetration tester, red team, Burp Suite, Metasploit, web security.",
        {"security", "pentest", "red team", "burp", "vulnerab"},
    ),
    EvalCase(
        "fullstack",
        "Fullstack engineer, React, Node.js, Postgres, TypeScript, AWS Lambda.",
        {"fullstack", "react", "node", "typescript", "javascript"},
    ),
    EvalCase(
        "fullstack",
        "Fullstack Python developer, Django, React, Postgres, REST APIs.",
        {"fullstack", "django", "python", "react", "api"},
    ),
    EvalCase(
        "fullstack",
        "Fullstack engineer, Ruby on Rails, React, Postgres, Heroku.",
        {"fullstack", "rails", "ruby", "react", "postgres"},
    ),
]
