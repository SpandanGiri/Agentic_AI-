from langgraph.graph import StateGraph,START,END
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from pydantic import BaseModel,Field
from typing import TypedDict,Annotated
import operator

load_dotenv()

class EvalutionScehma(BaseModel):
    feedback:str = Field(description='Detailed feedback for essay')
    score:int = Field(description='score out of 10',ge=0 ,le=10)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


structured_model = llm.with_structured_output(EvalutionScehma)

essay = """India in the Age of AI

As the world enters a transformative era defined by artificial intelligence (AI), India stands at a critical juncture — one where it can either emerge as a global leader in AI innovation or risk falling behind in the technology race. The age of AI brings with it immense promise as well as unprecedented challenges, and how India navigates this landscape will shape its socio-economic and geopolitical future.

India's strengths in the AI domain are rooted in its vast pool of skilled engineers, a thriving IT industry, and a growing startup ecosystem. With over 5 million STEM graduates annually and a burgeoning base of AI researchers, India possesses the intellectual capital required to build cutting-edge AI systems. Institutions like IITs, IIITs, and IISc have begun fostering AI research, while private players such as TCS, Infosys, and Wipro are integrating AI into their global services. In 2020, the government launched the National AI Strategy (AI for All) with a focus on inclusive growth, aiming to leverage AI in healthcare, agriculture, education, and smart mobility.

One of the most promising applications of AI in India lies in agriculture, where predictive analytics can guide farmers on optimal sowing times, weather forecasts, and pest control. In healthcare, AI-powered diagnostics can help address India’s doctor-patient ratio crisis, particularly in rural areas. Educational platforms are increasingly using AI to personalize learning paths, while smart governance tools are helping improve public service delivery and fraud detection.

However, the path to AI-led growth is riddled with challenges. Chief among them is the digital divide. While metropolitan cities may embrace AI-driven solutions, rural India continues to struggle with basic internet access and digital literacy. The risk of job displacement due to automation also looms large, especially for low-skilled workers. Without effective skilling and re-skilling programs, AI could exacerbate existing socio-economic inequalities.

Another pressing concern is data privacy and ethics. As AI systems rely heavily on vast datasets, ensuring that personal data is used transparently and responsibly becomes vital. India is still shaping its data protection laws, and in the absence of a strong regulatory framework, AI systems may risk misuse or bias.

To harness AI responsibly, India must adopt a multi-stakeholder approach involving the government, academia, industry, and civil society. Policies should promote open datasets, encourage responsible innovation, and ensure ethical AI practices. There is also a need for international collaboration, particularly with countries leading in AI research, to gain strategic advantage and ensure interoperability in global systems.

India’s demographic dividend, when paired with responsible AI adoption, can unlock massive economic growth, improve governance, and uplift marginalized communities. But this vision will only materialize if AI is seen not merely as a tool for automation, but as an enabler of human-centered development.

In conclusion, India in the age of AI is a story in the making — one of opportunity, responsibility, and transformation. The decisions we make today will not just determine India’s AI trajectory, but also its future as an inclusive, equitable, and innovation-driven society."""


prompt = f"Evaluate the language quality of the essay and provide the feedback and score out of 10 \n {essay}"

response = structured_model.invoke(prompt)


class UPSCState(TypedDict):
    essay:str
    language_feedback:str
    depth_feedback:str
    thought_feedback:str
    overall_feedback:str
    indivisual_score:Annotated[list[int],operator.add]
    avg_score:int



def evaluate_thought(state:UPSCState):
    prompt = f"Evaluate the clarity of thought of the essay and provide the feedback and score out of 10 \n {essay}"

    response = structured_model.invoke(prompt)

    return {'thought_feedback':response.feedback,'indivisual_score':[response.score]}

def evaluate_language(state:UPSCState):
    prompt = f"Evaluate the language of the essay and provide the feedback and score out of 10 \n {essay}"

    response = structured_model.invoke(prompt)

    return {'language_feedback':response.feedback,'indivisual_score':[response.score]}

def evaluate_depth(state:UPSCState):
    prompt = f"Evaluate the depth of thought of the essay and provide the feedback and score out of 10 \n {essay}"

    response = structured_model.invoke(prompt)

    return {'depth_feedback':response.feedback,'indivisual_score':[response.score]}


def final_evaluate(state:UPSCState):

    prompt = f"Based on the following feeback create a summarized feedback \\n language feedback - {state['language_feedback']} \\n depth of analysis feedback - {state['depth_feedback']} \\n  though feeback - {state['thought_feedback']} "
    final_feedback = llm.invoke(prompt)

    avg  = sum(state['indivisual_score'])/len(state['indivisual_score'])


    return {
        'final-feedback': final_feedback,
        'avg_score':avg
    }

graph = StateGraph(UPSCState)

graph.add_node('evaluate_thought',evaluate_thought)
graph.add_node('evaluate_depth',evaluate_depth)
graph.add_node('evaluate_language',evaluate_language)
graph.add_node('final_evaluate',final_evaluate)




graph.add_edge(START,'evaluate_thought')
graph.add_edge(START,'evaluate_depth')
graph.add_edge(START,'evaluate_language')

graph.add_edge('evaluate_thought','final_evaluate')
graph.add_edge('evaluate_depth','final_evaluate')
graph.add_edge('evaluate_language','final_evaluate')

graph.add_edge('final_evaluate',END)

workflow =  graph.compile()

initial_state = {
    'essay':essay
}

output = workflow.invoke(initial_state)

print(output)