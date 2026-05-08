# The Bullshit Detector

This tool can be run locally to get instant news validity verification. The LLM (set up in .env) will take a news item URL provided and run a web search with the generally agreed-upon neutral news providers (reuters, npr, apnews, bbc, also German newspapers DIE ZEIT and the public broadcaster tagesschau.de) to return an assessment of the truthworthiness of the reporting.

## Description

This is the current version, all in one. The code sets up the req. classes and includes the system and user prompts for

## Getting Started

### Dependencies

* The Bullshit Detector should run on any browser. 
* Libraries needed: os, json, streamlit, requests, enum, pydantic, bs4, sentence_transformers, sklearn.metrics.pairwise, dotenv import load_dotenv, openai (or alternative LLM provider), urllib.parse

### Executing program

* Make sure streamlit is set up and can trigger a local instance.
* Run "streamlit run BSD_V07_Demo.py"
* When UI is loaded, enter a single URL or type demo for a demonstration of three news items
```

## Help

Any advise for common problems or issues.
```
command to run if program contains helper info
```

## Authors

Balthasar von Weymarn (Github: MartinSeebeck)
Discord: balthasar_09461

## Version History

* 0.7
    * First stable pre-version
    * See [commit change]() or See [release history]()

## License

TBD - eventually, see LICENSE.md file for details

## Acknowledgments

Thank you Zisis for mentoring this project!
* [fvcproductions](https://gist.github.com/fvcproductions/1bfc2d4aecb01a834b46)
