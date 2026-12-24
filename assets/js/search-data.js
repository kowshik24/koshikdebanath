// entries shown in the search box (ctrl/cmd + k)
const searchEntries = [
  {
    "id": "nav-about",
    "title": "about",
    "section": "Navigation",
    "url": "/"
  },
  {
    "id": "nav-publications",
    "title": "publications",
    "section": "Navigation",
    "url": "/publications/"
  },
  {
    "id": "nav-projects",
    "title": "projects",
    "section": "Navigation",
    "url": "/projects/"
  },
  {
    "id": "nav-paper-summaries",
    "title": "Paper Summaries",
    "section": "Navigation",
    "url": "/paper-summaries/"
  },
  {
    "id": "nav-cv",
    "title": "cv",
    "section": "Navigation",
    "url": "/cv/"
  },
  {
    "id": "pub-debanath2026auditing",
    "title": "Auditing SHAP Explanations Against Known Failure Mechanisms in Predictive Maintenance",
    "section": "Publications",
    "url": "/publications/#debanath2026auditing"
  },
  {
    "id": "pub-debanath2026optimizing",
    "title": "Optimizing Semantic Retrieval for Bengali: A Comparative Analysis of Monolingual and Multilingual Embeddings with Matryoshka Representation Learning",
    "section": "Publications",
    "url": "/publications/#debanath2026optimizing"
  },
  {
    "id": "pub-debanath2026pinn",
    "title": "Physics-Informed Neural Networks for Real-Time Anomaly Detection in Power System Dynamics",
    "section": "Publications",
    "url": "/publications/#debanath2026pinn"
  },
  {
    "id": "pub-debanath2025bpinn",
    "title": "Bayesian Physics-Informed Neural Networks for Parameter Inference and Uncertainty Quantification in Reaction-Diffusion Models of Wound Healing",
    "section": "Publications",
    "url": "/publications/#debanath2025bpinn"
  },
  {
    "id": "pub-debanath2025advancing",
    "title": "Advancing Low-Resource NLP: Contextual Question Answering for Bengali Language Using Llama",
    "section": "Publications",
    "url": "/publications/#debanath2025advancing"
  },
  {
    "id": "pub-aich2025distinguishing",
    "title": "Distinguishing Between Formal and Colloquial: A Multilingual BERT Approach to Bengali Language Classification",
    "section": "Publications",
    "url": "/publications/#aich2025distinguishing"
  },
  {
    "id": "pub-debanath2025analyzing",
    "title": "Analyzing Bot Activity and Political Discourse in the 2024 U.S. Presidential Election: A Machine Learning Approach to Misinformation and Manipulation",
    "section": "Publications",
    "url": "/publications/#debanath2025analyzing"
  },
  {
    "id": "pub-aich2025distinguishing_human_ai",
    "title": "Distinguishing Human-Written and AI-Generated Text: A Comprehensive Study Using Explainable Artificial Intelligence in Text Classification",
    "section": "Publications",
    "url": "/publications/#aich2025distinguishing_human_ai"
  },
  {
    "id": "pub-debanath2023attention",
    "title": "An Attention-Based Deep Learning Approach to Knee Injury Classification from MRI Images",
    "section": "Publications",
    "url": "/publications/#debanath2023attention"
  },
  {
    "id": "project-papertocode",
    "title": "PaperToCode",
    "description": "Browser-based tool that converts research papers (PDF) into runnable Jupyter notebooks using generative AI.",
    "section": "Projects",
    "url": "/projects/papertocode/"
  },
  {
    "id": "project-fomi",
    "title": "FOMI",
    "description": "Frequency-Optimized Manifold Indexing: an experimental Python library for image vector similarity search and clustering.",
    "section": "Projects",
    "url": "/projects/fomi/"
  },
  {
    "id": "project-synthdetect",
    "title": "SynthDetect Ultra: AI Image Forensics",
    "description": "Advanced forensic tool to distinguish authentic photographs from AI-generated images (GANs, Diffusion). Uses explainable, physics-inspired and statistical features to detect synthetic \"fingerprints\" invisible to the naked eye.",
    "section": "Projects",
    "url": "/projects/synthdetect/"
  },
  {
    "id": "project-binance_agent",
    "title": "AI Investment Committee for Binance",
    "description": "Multi-agent AI system with specialized agents for cryptocurrency investment recommendations.",
    "section": "Projects",
    "url": "/projects/binance_agent/"
  },
  {
    "id": "project-ai_vs_human_detector",
    "title": "AI vs Human Text Detector",
    "description": "Interactive web application to classify human-written vs AI-generated text.",
    "section": "Projects",
    "url": "/projects/ai_vs_human_detector/"
  },
  {
    "id": "project-datascience_pilot",
    "title": "DataSciencePilot (RAG System)",
    "description": "Chat-based interface for querying custom PDFs using Pinecone and LLaMA-2.",
    "section": "Projects",
    "url": "/projects/datascience_pilot/"
  },
  {
    "id": "project-stock_forecasting",
    "title": "Stock Price Forecasting",
    "description": "LSTM models for stock price prediction in Bangladeshi and global markets.",
    "section": "Projects",
    "url": "/projects/stock_forecasting/"
  },
  {
    "id": "project-pinecone_integration_suite",
    "title": "Pinecone Integration Suite",
    "description": "Authored and published two Python libraries to simplify data handling for RAG systems.",
    "section": "Projects",
    "url": "/projects/pinecone_integration_suite/"
  },
  {
    "id": "project-attention_visualization",
    "title": "Attention Visualization Tool",
    "description": "Interactive tool to visualize attention mechanisms between sentences using various attention types and vector similarity measures.",
    "section": "Projects",
    "url": "/projects/attention_visualization/"
  },
  {
    "id": "project-convolution_visualizer",
    "title": "Interactive Convolution Visualizer",
    "description": "An interactive web-based tool to visualize and understand convolution operations in deep learning and image processing.",
    "section": "Projects",
    "url": "/projects/convolution_visualizer/"
  },
  {
    "id": "project-cvanalyzer_pro",
    "title": "CVAnalyzerPro",
    "description": "AI tool for automatically scoring candidate CVs against job requirements.",
    "section": "Projects",
    "url": "/projects/cvanalyzer_pro/"
  },
  {
    "id": "project-uber_ride_prediction",
    "title": "UberRidePrediction",
    "description": "XGBoost model packaged as Python module for Uber fare prediction.",
    "section": "Projects",
    "url": "/projects/uber_ride_prediction/"
  },
  {
    "id": "project-caption_craft",
    "title": "CaptionCraft",
    "description": "Web application to generate image captions using the Google Gemini Pro Vision API.",
    "section": "Projects",
    "url": "/projects/caption_craft/"
  },
  {
    "id": "project-market_price_prediction",
    "title": "Market Price Prediction",
    "description": "Implemented and compared multiple time-series models to predict product prices.",
    "section": "Projects",
    "url": "/projects/market_price_prediction/"
  },
  {
    "id": "project-movie_recommendation",
    "title": "Movie Recommendation",
    "description": "Implemented a KNN model using cosine similarity to recommend movies based on user input.",
    "section": "Projects",
    "url": "/projects/movie_recommendation/"
  },
  {
    "id": "project-potato_disease_classification",
    "title": "Potato Disease Classification",
    "description": "Built a CNN model achieving near-100% accuracy in classifying potato diseases from images.",
    "section": "Projects",
    "url": "/projects/potato_disease_classification/"
  },
  {
    "id": "project-diabetes_prediction",
    "title": "Diabetes Prediction",
    "description": "Constructed an Artificial Neural Network with PyTorch to predict patient diabetes status.",
    "section": "Projects",
    "url": "/projects/diabetes_prediction/"
  },
  {
    "id": "project-ai_companion_plugin",
    "title": "Obsidian AI Assistant Plugin",
    "description": "A TypeScript-based Obsidian community plugin integrating OpenAI APIs for context-aware assistance with multi-file context, history, and streaming responses.",
    "section": "Projects",
    "url": "/projects/ai_companion_plugin/"
  },
  {
    "id": "project-freerec",
    "title": "FreeRec",
    "description": "A free, private screen and camera recorder for Google Chrome. Records the screen, a window or a tab with a camera bubble, background effects and filters, presents on a built-in canvas, or takes screenshots. Everything is saved straight to a local folder: no account, no subscription, no upload.",
    "section": "Projects",
    "url": "/projects/freerec/"
  },
  {
    "id": "project-pixelcontext",
    "title": "PixelContext",
    "description": "Capture UI context from any webpage and export production-quality, AI-ready Markdown prompts. Built for engineers, designers, and product teams who need fast, structured UI feedback.",
    "section": "Projects",
    "url": "/projects/pixelcontext/"
  },
  {
    "id": "project-configsync",
    "title": "ConfigSync",
    "description": "Rust CLI that treats configuration as code, with versioning, diffing, and team-wide enforcement.",
    "section": "Projects",
    "url": "/projects/configsync/"
  },
  {
    "id": "project-atomic_sync",
    "title": "Atomic Sync",
    "description": "Real-time, end-to-end encrypted Obsidian sync plugin built on Supabase.",
    "section": "Projects",
    "url": "/projects/atomic_sync/"
  },
  {
    "id": "project-loom_local",
    "title": "Loom Local",
    "description": "Open-source, local-first Loom alternative for screen recording, packaged as a Chrome extension.",
    "section": "Projects",
    "url": "/projects/loom_local/"
  },
  {
    "id": "project-loom_clone",
    "title": "Loom Clone",
    "description": "Chrome extension for screen and camera recording that uploads videos directly to Google Drive.",
    "section": "Projects",
    "url": "/projects/loom_clone/"
  },
  {
    "id": "project-homeops",
    "title": "HomeOps",
    "description": "iOS \"digital glovebox\" for managing home information such as product warranties and receipts.",
    "section": "Projects",
    "url": "/projects/homeops/"
  }
];

document.querySelector("ninja-keys").data = [
  ...searchEntries.map(({ url, ...entry }) => ({ ...entry, handler: () => { window.location.href = url; } })),
  ...["light", "dark", "system"].map((mode) => ({ id: `${mode}-theme`, title: `Change theme to ${mode}`, section: "Theme", handler: () => setThemeSetting(mode) })),
];
