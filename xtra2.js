import "cheerio";
import 'dotenv/config'
import { createAgent, tool } from "langchain";
import { CheerioWebBaseLoader } from "@langchain/community/document_loaders/web/cheerio";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { MongoClient } from "mongodb";
import { MongoDBAtlasVectorSearch } from "@langchain/mongodb";
import {ChatCerebras} from '@langchain/cerebras';
import * as z from "zod";

// Load and chunk contents of blog
const pTagSelector = "p";
const cheerioLoader = new CheerioWebBaseLoader(
  "https://en.wikipedia.org/wiki/Eko_(film)",
  {
    selector: pTagSelector
  }
);
const docs = await cheerioLoader.load();

const splitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 200
});
const allSplits = await splitter.splitDocuments(docs);

const embeddings = new GoogleGenerativeAIEmbeddings({
    model:"gemini-embedding-001"
})

const client = new MongoClient(process.env.MONGO_URL || '');
const collection = client.db('test').collection("testcollection");
const vectorStore= new MongoDBAtlasVectorSearch(embeddings,{
    collection:collection,
    indexName:'vector_test_index',
    textKey:'text',
    embeddingKey:'embedding'
})

// Index chunks
await vectorStore.addDocuments(allSplits)


const retrieve = tool(
  async ({ query }) => {
    const retrievedDocs = await vectorStore.similaritySearch(query, 2);
    const serialized = retrievedDocs
      .map(
        (doc) => `Source: ${doc.metadata.source}\nContent: ${doc.text}`
      )
      .join("\n");
    return [serialized, retrievedDocs];
  },
  {
    name: "retrieve",
    description: "Retrieve information related to a query.",
    // schema: retrieveSchema,
    responseFormat: "content_and_artifact",
  }
);

const model = new ChatCerebras({
    apiKey: process.env.CEREB,
    model : 'llama3.1-8b'
});

const agent = createAgent({ model: model, tools: [retrieve] });

const answer = await agent.invoke({
    messages:[{
        role:'system',
        content:`You have access to a tool that retrieves context from a Wiki page. Use the tool no matter what to help answer user queries.`
    },{
        role:'user',
        content:'who apprehended peeyos?'
    }]
})
console.log(answer.messages.at(-1)?.content);
console.log(answer)

await client.close();