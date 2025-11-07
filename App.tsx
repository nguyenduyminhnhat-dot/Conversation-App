import React, { useState, useRef, useCallback, useEffect } from 'react';
import { GoogleGenAI, LiveSession, LiveServerMessage, Modality } from "@google/genai";
import { MicrophoneIcon, StopIcon, UserIcon, GeminiIcon } from './components/icons';
import type { TranscriptTurn } from './types';

// Audio utility functions as per Gemini documentation
function decode(base64: string): Uint8Array {
  const binaryString = atob(base64);
  const len = binaryString.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binaryString.charCodeAt(i);
  }
  return bytes;
}

async function decodeAudioData(
  data: Uint8Array,
  ctx: AudioContext,
  sampleRate: number,
  numChannels: number,
): Promise<AudioBuffer> {
  const dataInt16 = new Int16Array(data.buffer);
  const frameCount = dataInt16.length / numChannels;
  const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);

  for (let channel = 0; channel < numChannels; channel++) {
    const channelData = buffer.getChannelData(channel);
    for (let i = 0; i < frameCount; i++) {
      channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
    }
  }
  return buffer;
}

function createBlob(data: Float32Array): { data: string; mimeType: string; } {
    const l = data.length;
    const int16 = new Int16Array(l);
    for (let i = 0; i < l; i++) {
      int16[i] = data[i] * 32768;
    }
    const bytes = new Uint8Array(int16.buffer);
    let binary = '';
    const len = bytes.byteLength;
    for (let i = 0; i < len; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return {
        data: btoa(binary),
        mimeType: 'audio/pcm;rate=16000',
    };
}


const App: React.FC = () => {
    const [isSessionActive, setIsSessionActive] = useState<boolean>(false);
    const [status, setStatus] = useState<string>('Idle. Click "Start Conversation" to begin.');
    const [transcripts, setTranscripts] = useState<TranscriptTurn[]>([]);
    const [currentTurn, setCurrentTurn] = useState<Partial<TranscriptTurn>>({});
    const [lessonText, setLessonText] = useState<string>('');

    const sessionPromiseRef = useRef<Promise<LiveSession> | null>(null);
    const streamRef = useRef<MediaStream | null>(null);
    const inputAudioContextRef = useRef<AudioContext | null>(null);
    const outputAudioContextRef = useRef<AudioContext | null>(null);
    const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
    const mediaStreamSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
    const nextStartTimeRef = useRef<number>(0);
    const audioSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
    
    const transcriptEndRef = useRef<HTMLDivElement>(null);

    useEffect(() => {
        transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [transcripts, currentTurn]);

    const stopConversation = useCallback(async () => {
        setStatus('Stopping session...');
        if (sessionPromiseRef.current) {
            const session = await sessionPromiseRef.current;
            session.close();
            sessionPromiseRef.current = null;
        }

        if (streamRef.current) {
            streamRef.current.getTracks().forEach(track => track.stop());
            streamRef.current = null;
        }

        if (scriptProcessorRef.current && mediaStreamSourceRef.current) {
            mediaStreamSourceRef.current.disconnect();
            scriptProcessorRef.current.disconnect();
            scriptProcessorRef.current = null;
            mediaStreamSourceRef.current = null;
        }

        if (inputAudioContextRef.current && inputAudioContextRef.current.state !== 'closed') {
            await inputAudioContextRef.current.close();
            inputAudioContextRef.current = null;
        }
        
        if (outputAudioContextRef.current && outputAudioContextRef.current.state !== 'closed') {
            await outputAudioContextRef.current.close();
            outputAudioContextRef.current = null;
        }

        audioSourcesRef.current.forEach(source => source.stop());
        audioSourcesRef.current.clear();
        nextStartTimeRef.current = 0;
        
        setIsSessionActive(false);
        setStatus('Idle. Click "Start Conversation" to begin.');
        if (currentTurn.userInput || currentTurn.modelOutput) {
            setTranscripts(prev => [...prev, {userInput: currentTurn.userInput ?? '', modelOutput: currentTurn.modelOutput ?? ''}]);
        }
        setCurrentTurn({});

    }, [currentTurn]);

    const startConversation = useCallback(async () => {
        setStatus('Initializing...');
        try {
            if (!process.env.API_KEY) {
                throw new Error("API_KEY environment variable not set.");
            }
            const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
            
            streamRef.current = await navigator.mediaDevices.getUserMedia({ audio: true });
            
            inputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });
            outputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
            
            setIsSessionActive(true);
            setStatus('Connecting to Gemini...');
            setTranscripts([]);
            setCurrentTurn({});
            
            const baseSystemInstruction = 'You are a helpful and friendly conversational AI. Your responses should be concise and to the point.';
            const finalSystemInstruction = lessonText
                ? `${baseSystemInstruction}\n\n---\nBase the conversation on the following text:\n\n${lessonText}\n---`
                : baseSystemInstruction;

            sessionPromiseRef.current = ai.live.connect({
                model: 'gemini-2.5-flash-native-audio-preview-09-2025',
                config: {
                    responseModalities: [Modality.AUDIO],
                    inputAudioTranscription: {},
                    outputAudioTranscription: {},
                    systemInstruction: finalSystemInstruction,
                },
                callbacks: {
                    onopen: () => {
                        setStatus('Listening... Speak now.');
                        const source = inputAudioContextRef.current!.createMediaStreamSource(streamRef.current!);
                        const scriptProcessor = inputAudioContextRef.current!.createScriptProcessor(4096, 1, 1);
                        
                        scriptProcessor.onaudioprocess = (audioProcessingEvent) => {
                            const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
                            const pcmBlob = createBlob(inputData);
                            sessionPromiseRef.current?.then((session) => {
                                session.sendRealtimeInput({ media: pcmBlob });
                            });
                        };
                        
                        source.connect(scriptProcessor);
                        scriptProcessor.connect(inputAudioContextRef.current!.destination);
                        mediaStreamSourceRef.current = source;
                        scriptProcessorRef.current = scriptProcessor;
                    },
                    onmessage: async (message: LiveServerMessage) => {
                        let currentInput = currentTurn.userInput ?? '';
                        let currentOutput = currentTurn.modelOutput ?? '';
                        
                        if (message.serverContent?.inputTranscription) {
                            currentInput += message.serverContent.inputTranscription.text;
                            setCurrentTurn({ userInput: currentInput, modelOutput: currentOutput });
                        }
                        
                        if (message.serverContent?.outputTranscription) {
                            currentOutput += message.serverContent.outputTranscription.text;
                            setCurrentTurn({ userInput: currentInput, modelOutput: currentOutput });
                        }

                        if (message.serverContent?.turnComplete) {
                            setTranscripts(prev => [...prev, {userInput: currentInput, modelOutput: currentOutput}]);
                            setCurrentTurn({});
                        }
                        
                        const base64Audio = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
                        if (base64Audio) {
                            const audioBuffer = await decodeAudioData(decode(base64Audio), outputAudioContextRef.current!, 24000, 1);
                            const source = outputAudioContextRef.current!.createBufferSource();
                            source.buffer = audioBuffer;
                            source.connect(outputAudioContextRef.current!.destination);
                            
                            const currentTime = outputAudioContextRef.current!.currentTime;
                            nextStartTimeRef.current = Math.max(nextStartTimeRef.current, currentTime);
                            
                            source.start(nextStartTimeRef.current);
                            nextStartTimeRef.current += audioBuffer.duration;
                            
                            audioSourcesRef.current.add(source);
                            source.addEventListener('ended', () => {
                                audioSourcesRef.current.delete(source);
                            });
                        }
                    },
                    onerror: (e: ErrorEvent) => {
                        console.error('Session error:', e);
                        setStatus(`Error: ${e.message}. Please try again.`);
                        stopConversation();
                    },
                    onclose: () => {
                        console.log('Session closed.');
                        // stopConversation handles state reset, so we avoid calling it here to prevent loops.
                        if (isSessionActive) {
                            setStatus('Session closed unexpectedly. Please start a new conversation.');
                            setIsSessionActive(false);
                        }
                    },
                },
            });
            
        } catch (error) {
            console.error('Failed to start conversation:', error);
            setStatus(`Error: ${(error as Error).message}`);
            setIsSessionActive(false);
        }
    }, [stopConversation, isSessionActive, currentTurn, lessonText]);

    useEffect(() => {
        return () => {
            if (isSessionActive) {
                stopConversation();
            }
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const renderTurn = (turn: Partial<TranscriptTurn>, key: string | number, isCurrent: boolean) => (
        <div key={key} className={`p-4 rounded-lg ${isCurrent ? 'bg-blue-900/30' : ''}`}>
            {turn.userInput && (
                <div className="flex items-start gap-3 mb-2">
                    <div className="flex-shrink-0 p-2 bg-gray-700 rounded-full"><UserIcon /></div>
                    <div>
                        <p className="font-semibold text-sky-300">You</p>
                        <p className="text-gray-300">{turn.userInput}</p>
                    </div>
                </div>
            )}
            {turn.modelOutput && (
                <div className="flex items-start gap-3">
                    <div className="flex-shrink-0 p-2 bg-gray-700 rounded-full"><GeminiIcon /></div>
                    <div>
                        <p className="font-semibold text-purple-300">Gemini</p>
                        <p className="text-gray-300">{turn.modelOutput}</p>
                    </div>
                </div>
            )}
        </div>
    );
    
    return (
        <div className="min-h-screen bg-gray-900 text-gray-100 flex flex-col font-sans">
            <header className="p-4 border-b border-gray-700 shadow-lg">
                <h1 className="text-2xl font-bold text-center text-transparent bg-clip-text bg-gradient-to-r from-sky-400 to-purple-500">
                    Gemini Live Conversation
                </h1>
            </header>
            
            <main className="flex-grow p-4 md:p-6 flex flex-col overflow-hidden">
                <div className="flex-grow flex flex-col md:flex-row gap-4 min-h-0">
                    {/* Left Panel: Text Lesson */}
                    <div className="md:w-2/5 flex flex-col">
                        <label htmlFor="lesson-text" className="block text-sm font-medium text-gray-400 mb-2">
                            Optional: Add a Text Lesson to guide the conversation
                        </label>
                        <textarea
                            id="lesson-text"
                            className="w-full flex-grow resize-none bg-gray-800 border border-gray-700 rounded-lg p-2 text-gray-300 focus:ring-2 focus:ring-sky-500 focus:outline-none transition disabled:opacity-50 disabled:cursor-not-allowed"
                            placeholder="Paste your text lesson here..."
                            value={lessonText}
                            onChange={(e) => setLessonText(e.target.value)}
                            disabled={isSessionActive}
                        />
                    </div>

                    {/* Right Panel: Transcript */}
                    <div className="flex-grow md:w-3/5 flex flex-col min-h-0">
                        <div className="flex-grow overflow-y-auto space-y-4 pr-2 bg-gray-800/50 rounded-lg p-4 custom-scrollbar">
                            {transcripts.length === 0 && !currentTurn.userInput && !currentTurn.modelOutput && (
                                <div className="flex items-center justify-center h-full text-gray-500">
                                    Your conversation transcript will appear here.
                                </div>
                            )}
                            {transcripts.map((turn, index) => renderTurn(turn, index, false))}
                            {(currentTurn.userInput || currentTurn.modelOutput) && renderTurn(currentTurn, 'current', true)}
                            <div ref={transcriptEndRef} />
                        </div>
                    </div>
                </div>
            </main>

            <footer className="sticky bottom-0 bg-gray-900 p-4 border-t border-gray-700">
                <div className="max-w-3xl mx-auto flex flex-col items-center gap-4">
                    <p className="text-center text-gray-400 h-6">{status}</p>
                    <button
                        onClick={isSessionActive ? stopConversation : startConversation}
                        disabled={!isSessionActive && status.startsWith('Initializing')}
                        className={`relative w-20 h-20 rounded-full flex items-center justify-center transition-all duration-300 ease-in-out text-white shadow-lg focus:outline-none focus:ring-4 focus:ring-opacity-50
                            ${isSessionActive ? 'bg-red-600 hover:bg-red-700 focus:ring-red-500' : 'bg-blue-600 hover:bg-blue-700 focus:ring-blue-500'}
                            ${!isSessionActive && status.startsWith('Initializing') ? 'opacity-50 cursor-not-allowed' : ''}
                        `}
                    >
                        {isSessionActive && <div className="absolute inset-0 rounded-full bg-red-500/50 animate-ping"></div>}
                        {isSessionActive ? <StopIcon /> : <MicrophoneIcon />}
                    </button>
                </div>
            </footer>
            <style>{`
                .custom-scrollbar::-webkit-scrollbar { width: 8px; }
                .custom-scrollbar::-webkit-scrollbar-track { background: #1f2937; }
                .custom-scrollbar::-webkit-scrollbar-thumb { background: #4b5563; border-radius: 4px; }
                .custom-scrollbar::-webkit-scrollbar-thumb:hover { background: #6b7280; }
            `}</style>
        </div>
    );
};

export default App;
