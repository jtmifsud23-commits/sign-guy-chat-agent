/**
 * OpenAI Service
 * Adapts the Shopify shop-chat-agent Claude-style flow to OpenAI.
 */

import OpenAI from "openai";
import AppConfig from "./config.server";
import systemPrompts from "../prompts/prompts.json";

export function createOpenAIService(apiKey = process.env.OPENAI_API_KEY) {
  const openai = new OpenAI({ apiKey });

  const getSystemPrompt = (promptType) => {
    return (
      systemPrompts.systemPrompts[promptType]?.content ||
      systemPrompts.systemPrompts[AppConfig.api.defaultPromptType].content
    );
  };

  const toOpenAITools = (tools = []) => {
    return tools.map((tool) => ({
      type: "function",
      function: {
        name: tool.name,
        description: tool.description || "",
        parameters: tool.input_schema || tool.inputSchema || {
          type: "object",
          properties: {},
        },
      },
    }));
  };

  /**
   * OpenAI requires every assistant tool_call to be immediately followed
   * by matching tool messages. Stored chat history can contain orphaned
   * tool calls from previous turns, so we strip invalid historical tool calls.
   */
  const sanitizeOpenAIMessages = (messages = []) => {
    const cleaned = [];

    for (let i = 0; i < messages.length; i += 1) {
      const message = messages[i];

      if (
        message.role === "assistant" &&
        Array.isArray(message.tool_calls) &&
        message.tool_calls.length > 0
      ) {
        const requiredIds = new Set(
          message.tool_calls.map((toolCall) => toolCall.id).filter(Boolean),
        );

        const followingToolMessages = [];
        let j = i + 1;

        while (j < messages.length && messages[j].role === "tool") {
          followingToolMessages.push(messages[j]);
          j += 1;
        }

        const responseIds = new Set(
          followingToolMessages
            .map((toolMessage) => toolMessage.tool_call_id)
            .filter(Boolean),
        );

        const hasAllToolResponses =
          requiredIds.size > 0 &&
          [...requiredIds].every((id) => responseIds.has(id));

        if (hasAllToolResponses) {
          cleaned.push(message, ...followingToolMessages);
          i = j - 1;
        } else {
          cleaned.push({
            role: "assistant",
            content:
              message.content ||
              "I checked the store information and can continue helping.",
          });

          i = j - 1;
        }

        continue;
      }

      if (message.role === "tool") {
        continue;
      }

      cleaned.push(message);
    }

    return cleaned;
  };

  const toOpenAIMessages = (messages = [], systemInstruction) => {
    const converted = [{ role: "system", content: systemInstruction }];

    for (const message of messages) {
      if (typeof message.content === "string") {
        converted.push({
          role: message.role,
          content: message.content,
        });
        continue;
      }

      if (Array.isArray(message.content)) {
        const toolResults = message.content.filter(
          (item) => item.type === "tool_result",
        );

        if (toolResults.length > 0) {
          for (const result of toolResults) {
            converted.push({
              role: "tool",
              tool_call_id: result.tool_use_id,
              content:
                typeof result.content === "string"
                  ? result.content
                  : JSON.stringify(result.content),
            });
          }

          continue;
        }

        const textContent = message.content
          .filter((item) => item.type === "text")
          .map((item) => item.text)
          .join("\n");

        const toolUses = message.content.filter(
          (item) => item.type === "tool_use",
        );

        if (message.role === "assistant" && toolUses.length > 0) {
          converted.push({
            role: "assistant",
            content: textContent || null,
            tool_calls: toolUses.map((toolUse) => ({
              id: toolUse.id,
              type: "function",
              function: {
                name: toolUse.name,
                arguments: JSON.stringify(toolUse.input || {}),
              },
            })),
          });
        } else {
          converted.push({
            role: message.role,
            content: textContent || "",
          });
        }
      }
    }

    return sanitizeOpenAIMessages(converted);
  };

  const streamConversation = async (
    { messages, promptType = AppConfig.api.defaultPromptType, tools },
    streamHandlers,
  ) => {
    const systemInstruction = getSystemPrompt(promptType);
    const openaiMessages = toOpenAIMessages(messages, systemInstruction);
    const openaiTools = tools && tools.length > 0 ? toOpenAITools(tools) : undefined;

    const stream = await openai.chat.completions.create({
      model: process.env.OPENAI_MODEL || AppConfig.api.defaultModel,
      messages: openaiMessages,
      tools: openaiTools,
      tool_choice: openaiTools ? "auto" : undefined,
      stream: true,
    });

    let text = "";
    const toolCallMap = new Map();

    for await (const chunk of stream) {
      const delta = chunk.choices?.[0]?.delta;

      if (delta?.content) {
        text += delta.content;

        if (streamHandlers.onText) {
          streamHandlers.onText(delta.content);
        }
      }

      if (delta?.tool_calls) {
        for (const toolCallDelta of delta.tool_calls) {
          const index = toolCallDelta.index;
          const existing =
            toolCallMap.get(index) || {
              id: toolCallDelta.id || "",
              name: "",
              arguments: "",
            };

          if (toolCallDelta.id) existing.id = toolCallDelta.id;
          if (toolCallDelta.function?.name) {
            existing.name += toolCallDelta.function.name;
          }
          if (toolCallDelta.function?.arguments) {
            existing.arguments += toolCallDelta.function.arguments;
          }

          toolCallMap.set(index, existing);
        }
      }
    }

    const content = [];

    if (text) {
      content.push({ type: "text", text });

      if (streamHandlers.onContentBlock) {
        streamHandlers.onContentBlock({ type: "text", text });
      }
    }

    for (const toolCall of toolCallMap.values()) {
      let input = {};

      try {
        input = toolCall.arguments ? JSON.parse(toolCall.arguments) : {};
      } catch (error) {
        console.error("Could not parse OpenAI tool arguments:", error);
      }

      content.push({
        type: "tool_use",
        id: toolCall.id,
        name: toolCall.name,
        input,
      });
    }

    const finalMessage = {
      role: "assistant",
      content,
      stop_reason: toolCallMap.size > 0 ? "tool_use" : "end_turn",
    };

    if (streamHandlers.onMessage) {
      streamHandlers.onMessage(finalMessage);
    }

    if (streamHandlers.onToolUse) {
      for (const item of content) {
        if (item.type === "tool_use") {
          await streamHandlers.onToolUse(item);
        }
      }
    }

    return finalMessage;
  };

  return { streamConversation, getSystemPrompt };
}

export default { createOpenAIService };