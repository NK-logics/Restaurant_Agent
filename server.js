import express, { response } from "express";
import dotenv from "dotenv";
import path from "path";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { DynamicStructuredTool } from "@langchain/core/tools";
import { ChatPromptTemplate } from "langchain/prompts";
import { AgentExecutor, createToolCallingAgent } from "langchain/agents";
import { z } from "zod";

dotenv.config();
const __dirname = path.resolve();

const app = express();
app.use(express.json());

// ✅ Gemini Model
const model = new ChatGoogleGenerativeAI({
  model: "models/gemini-2.5-flash",
  maxOutputTokens: 2048,
  temperature: 0.7,
  apiKey: process.env.GOOGLE_API_KEY,
});

// ✅ Define Tool
const getMenuTool = new DynamicStructuredTool({
  name: "getMenu",
  description:
    "Returns today's menu for breakfast, lunch, or dinner. Use this tool to answer menu-related queries.",
  schema: z.object({
    category: z.string().describe("Type of meal: breakfast, lunch, or dinner"),
  }),
  func: async ({ category }) => {
    const menus = {
      breakfast: "Aloo Paratha, Poha, Masala Chai",
      lunch: "Paneer Butter Masala, Dal Fry, Jeera Rice, Roti",
      dinner: "Veg Biryani, Raita, Salad, Gulab Jamun",
    };
    return menus[category.toLowerCase()] || "No menu found for that category.";
  },
});

// ✅ Define Prompt
const prompt = ChatPromptTemplate.fromMessages([
  ["system", "You are a helpful restaurant assistant."],
  ["human", "{input}"],
  ["ai", "{agent_scratchpad}"],
]);

// ✅ Create Agent
const agent = await createToolCallingAgent({
  llm: model,
  tools: [getMenuTool],
  prompt,
});

// ✅ Executor
const executor = await AgentExecutor.fromAgentAndTools({
  agent,
  tools: [getMenuTool],
  verbose: true,
  maxIterations: 1,
  returnIntermediateSteps: true,
});

// ✅ Chat endpoint (matches frontend)
app.post("/api/chat", async (req, res) => {
  const userInput = req.body.input;
  console.log("User Input:", userInput);

  try {
    const response = await executor.invoke({ input: userInput });
    const data = response?.intermediateSteps?.[0]?.observation;

    if (response.output && response.output !== "Agent stopped due to max iterations.") {
      console.log("Response:", response);
      return res.json({ output: response.output });
    } 
    else if (data) {
      return res.json({ output: data });
    }

    res.status(500).json({
      output: "Agent could not find a valid answer",
    });

  } catch (err) {
    console.error("Error:", err);
    res.status(500).json({
      output: "Sorry, something went wrong. Please try again.",
    });
  }
});

// ✅ Serve frontend
app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "public", "index.html"));
});

// ✅ Start server
app.listen(3000, () => {
  console.log("🚀 Server running on http://localhost:3000");
});
